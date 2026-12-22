from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .utils import pick_device
from .diag_analyse import load_from_checkpoint, _batch, _cos, _decode
from .metrics import renorm_airfoil, shape_distance, save_json

@torch.no_grad()
def _gen_delta(ddpm, net, b, shape, sampler, num_steps, n_avg):
    acc = None
    for _ in range(int(n_avg)):
        if sampler == "ddim":
            d = ddpm.ddim_sample(
                net,
                shape,
                b["grad"],
                b["z_current"],
                b["c"],
                b["alpha"],
                num_steps=num_steps,
                z_initial=b["z_initial"],
                z_from_initial=b["z_from_initial"],
            )
        else:
            d = ddpm.sample(
                net,
                shape,
                b["grad"],
                b["z_current"],
                b["c"],
                b["alpha"],
                z_initial=b["z_initial"],
                z_from_initial=b["z_from_initial"],
            )
        acc = d if acc is None else acc + d
    return acc / float(n_avg)

@torch.no_grad()
def sampler_table(net, ddpm, ae, ds, pairs, stats, cfg, device, max_samples, n_avg, ddim_steps):
    n = min(max_samples, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(int)
    b = _batch(ds, idxs, device)
    zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    delta_true = b["delta"] * d_std + d_mean
    target = pairs["next_airfoils_np"][idxs]

    configs = [
        ("DDPM-1000 x1", "ddpm", None, 1),
        (f"DDPM-1000 x{n_avg}", "ddpm", None, n_avg),
        (f"DDIM-{ddim_steps} x1", "ddim", ddim_steps, 1),
        (f"DDIM-{ddim_steps} x{n_avg}", "ddim", ddim_steps, n_avg),
    ]
    rows = []
    for name, sampler, steps, k in configs:
        dp_norm = _gen_delta(ddpm, net, b, (n, zc, npnts), sampler, steps, k)
        dp = dp_norm * d_std + d_mean
        mag = (dp.reshape(n, -1).norm(dim=1) / torch.clamp(delta_true.reshape(n, -1).norm(dim=1), min=1e-12)).cpu().numpy()
        cos = _cos(dp, delta_true)
        decoded = _decode(ae, b["z_current"] + dp, cfg)
        xy, sh = [], []
        for i in range(n):
            g = renorm_airfoil(decoded[i]); t = renorm_airfoil(target[i])
            if g is not None and t is not None and g.shape == t.shape:
                xy.append(float(np.mean((g - t) ** 2)))
                sd = shape_distance(g, t)
                if sd is not None:
                    sh.append(sd["mse"])
        rows.append({
            "sampler": name,
            "model_calls": (ddpm.timesteps if sampler == "ddpm" else steps) * k,
            "xy_mse": float(np.mean(xy)) if xy else float("nan"),
            "shape_mse": float(np.mean(sh)) if sh else float("nan"),
            "direction_cosine_median": float(np.median(cos)),
            "magnitude_ratio_median": float(np.median(mag)),
        })
    return rows

def beta_end_snr_sweep(ds, beta_start, beta_end_list, T):
    dn = ds.delta_norm.reshape(len(ds), -1).astype(np.float32)
    dim = dn.shape[1]
    dl2 = np.linalg.norm(dn, axis=1)
    out = []
    for be in beta_end_list:
        betas = np.linspace(beta_start, be, T, dtype=np.float64)
        abar_T = float(np.prod(1.0 - betas))
        sigma_T = float(np.sqrt(1.0 - abar_T))
        snr = dl2 / (np.sqrt(dim) * sigma_T)
        out.append({"beta_end": be, "sigma_T": sigma_T,
                    "snr_mean": float(np.mean(snr)), "frac_below_noise_floor": float(np.mean(snr < 1.0))})
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--max_samples", type=int, default=256)
    p.add_argument("--n_avg", type=int, default=8)
    p.add_argument("--ddim_steps", type=int, default=5)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "sampler_sweep"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[sweep] checkpoint={args.checkpoint} device={device} test_pairs={len(ds)} n={min(args.max_samples,len(ds))}")

    snr_rows = beta_end_snr_sweep(ds, cfg.beta_start, [0.02, 0.01, 0.005, 0.002, 0.001], cfg.timesteps)
    print("\n=== beta_end SNR sweep (no training) — normalized delta vs noise floor ===")
    print(f"{'beta_end':>10}{'sigma_T':>10}{'snr_mean':>10}{'frac<floor':>12}")
    for r in snr_rows:
        flag = "  <- current" if abs(r["beta_end"] - cfg.beta_end) < 1e-9 else ""
        print(f"{r['beta_end']:>10.4f}{r['sigma_T']:>10.3f}{r['snr_mean']:>10.3f}{r['frac_below_noise_floor']:>12.1%}{flag}")

    rows = sampler_table(net, ddpm, ae, ds, pairs, stats, cfg, device, args.max_samples, args.n_avg, args.ddim_steps)
    print("\n=== sampler / averaging sweep (no training) ===")
    print(f"{'sampler':<16}{'calls':>7}{'xy_mse':>12}{'shape_mse':>12}{'cos_med':>9}{'mag_med':>9}")
    for r in rows:
        print(f"{r['sampler']:<16}{r['model_calls']:>7}{r['xy_mse']:>12.3e}{r['shape_mse']:>12.3e}"
              f"{r['direction_cosine_median']:>9.3f}{r['magnitude_ratio_median']:>9.3f}")

    save_json({"beta_end_snr_sweep": snr_rows, "sampler_sweep": rows,
               "current_config": {"beta_start": cfg.beta_start, "beta_end": cfg.beta_end, "timesteps": cfg.timesteps}},
              out / "sampler_sweep.json")
    print(f"\n[sweep] saved -> {out / 'sampler_sweep.json'}")

if __name__ == "__main__":
    main()
