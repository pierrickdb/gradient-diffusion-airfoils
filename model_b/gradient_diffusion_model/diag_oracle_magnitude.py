from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .diag_analyse import load_from_checkpoint, _batch
from .diag_waviness import waviness_scores
from .metrics import renorm_airfoil, save_json
from .plotting import _decode_z
from .utils import pick_device

@torch.no_grad()
def generate_pred_delta(net, ddpm, ds, cfg, device, batch_size=256):
    n = len(ds)
    zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    steps = getattr(cfg, "eval_ddim_steps", None)
    n_avg = max(1, int(getattr(cfg, "eval_n_avg", 1) or 1))
    avg_mode = getattr(cfg, "eval_avg_mode", "mean")
    out = []
    for start in range(0, n, batch_size):
        idx = list(range(start, min(start + batch_size, n)))
        b = _batch(ds, idx, device)
        samples = []
        for _ in range(n_avg):
            if steps:
                samples.append(ddpm.ddim_sample(
                    net,
                    (len(idx), zc, npnts),
                    b["grad"],
                    b["z_current"],
                    b["c"],
                    b["alpha"],
                    num_steps=int(steps),
                    z_initial=b["z_initial"],
                    z_from_initial=b["z_from_initial"],
                ))
            else:
                samples.append(ddpm.sample(
                    net,
                    (len(idx), zc, npnts),
                    b["grad"],
                    b["z_current"],
                    b["c"],
                    b["alpha"],
                    z_initial=b["z_initial"],
                    z_from_initial=b["z_from_initial"],
                ))
        samples_t = torch.stack(samples, 0)
        mean_delta = samples_t.mean(0)
        if avg_mode == "magpreserve" and n_avg > 1:
            per_mag = samples_t.flatten(2).norm(dim=2).mean(0)
            mean_mag = mean_delta.flatten(1).norm(dim=1).clamp_min(1e-8)
            mean_delta = mean_delta * (per_mag / mean_mag).view(-1, *([1] * (mean_delta.ndim - 1)))
        out.append(mean_delta.cpu())
    return torch.cat(out, 0).to(device)

@torch.no_grad()
def xy_mse_for_delta(ae, z_current, delta_raw, target, cfg):
    decoded = _decode_z(ae, z_current + delta_raw, cfg)
    xy = np.full(len(target), np.nan, dtype=np.float32)
    for i in range(len(target)):
        gen = renorm_airfoil(decoded[i])
        tru = renorm_airfoil(target[i])
        if gen is not None and tru is not None and gen.shape == tru.shape:
            xy[i] = float(np.mean((gen - tru) ** 2))
    return xy

def bucket_stats(mask, actual, pred_dir_true_mag, true_dir_pred_mag, cos, mag_ratio):
    idx = np.where(mask)[0]
    if idx.size == 0:
        return None
    med = lambda a: float(np.nanmedian(a[idx])) if np.isfinite(a[idx]).any() else float("nan")
    mean = lambda a: float(np.nanmean(a[idx])) if np.isfinite(a[idx]).any() else float("nan")
    return {
        "n": int(idx.size),
        "actual_xy_mse_median": med(actual),
        "actual_xy_mse_mean": mean(actual),
        "model_direction_true_magnitude_xy_mse_median": med(pred_dir_true_mag),
        "true_direction_model_magnitude_xy_mse_median": med(true_dir_pred_mag),
        "cosine_median": float(np.nanmedian(cos[idx])),
        "magnitude_ratio_median": float(np.nanmedian(mag_ratio[idx])),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag_oracle_magnitude"
    out.mkdir(parents=True, exist_ok=True)

    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    dp_norm = generate_pred_delta(net, ddpm, ds, cfg, device, args.batch_size)
    dt_norm = torch.from_numpy(ds.delta_norm).to(device)
    dp = dp_norm * d_std + d_mean
    dt = dt_norm * d_std + d_mean
    z_current = torch.from_numpy(ds.z_current).to(device)
    target = pairs["next_airfoils_np"]

    dp_flat = dp.flatten(1)
    dt_flat = dt.flatten(1)
    dp_norm_l2 = dp_flat.norm(dim=1).clamp_min(1e-12)
    dt_norm_l2 = dt_flat.norm(dim=1).clamp_min(1e-12)
    pred_dir_true_mag = (dp_flat / dp_norm_l2[:, None] * dt_norm_l2[:, None]).reshape_as(dp)
    true_dir_pred_mag = (dt_flat / dt_norm_l2[:, None] * dp_norm_l2[:, None]).reshape_as(dt)
    cos = ((dp_flat * dt_flat).sum(1) / (dp_norm_l2 * dt_norm_l2)).detach().cpu().numpy()
    mag_ratio = (dp_norm_l2 / dt_norm_l2).detach().cpu().numpy()

    actual_xy = xy_mse_for_delta(ae, z_current, dp, target, cfg)
    pred_dir_true_mag_xy = xy_mse_for_delta(ae, z_current, pred_dir_true_mag, target, cfg)
    true_dir_pred_mag_xy = xy_mse_for_delta(ae, z_current, true_dir_pred_mag, target, cfg)

    wav_curr = waviness_scores(pairs["current_airfoils_np"])
    wav_next = waviness_scores(pairs["next_airfoils_np"])
    delta_wav = wav_next - wav_curr
    lo, hi = np.percentile(delta_wav, 33), np.percentile(delta_wav, 67)
    masks = {
        "wavy_to_smooth": delta_wav <= lo,
        "flat": (delta_wav > lo) & (delta_wav < hi),
        "smooth_to_wavy": delta_wav >= hi,
        "all": np.ones(len(delta_wav), dtype=bool),
    }
    summary = {
        key: bucket_stats(mask, actual_xy, pred_dir_true_mag_xy, true_dir_pred_mag_xy, cos, mag_ratio)
        for key, mask in masks.items()
    }
    result = {
        "definition": {
            "actual": "model direction and model magnitude",
            "model_direction_true_magnitude": "model direction rescaled to true latent-step magnitude",
            "true_direction_model_magnitude": "true direction rescaled to model latent-step magnitude",
        },
        "summary": summary,
        "interpretation": "If model_direction_true_magnitude improves much more, magnitude is the bottleneck. If true_direction_model_magnitude improves much more, direction is the bottleneck.",
    }
    save_json(result, out / "oracle_magnitude_diagnosis.json")

    keys = ["wavy_to_smooth", "flat", "smooth_to_wavy"]
    xs = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.25
    ax.bar(xs - width, [summary[k]["actual_xy_mse_median"] for k in keys], width, label="actual")
    ax.bar(xs, [summary[k]["model_direction_true_magnitude_xy_mse_median"] for k in keys], width, label="model dir + true mag")
    ax.bar(xs + width, [summary[k]["true_direction_model_magnitude_xy_mse_median"] for k in keys], width, label="true dir + model mag")
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace("_", "->") for k in keys])
    ax.set_ylabel("median decoded XY MSE")
    ax.set_title("Oracle direction/magnitude split by waviness direction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "oracle_magnitude_by_waviness.png", dpi=200)
    plt.close(fig)
    print(f"[oracle] saved {out / 'oracle_magnitude_diagnosis.json'}")

if __name__ == "__main__":
    main()
