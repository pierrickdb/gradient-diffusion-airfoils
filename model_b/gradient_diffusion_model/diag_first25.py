from __future__ import annotations

import argparse
import csv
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

from .diag_analyse import load_from_checkpoint
from .diag_oracle_magnitude import generate_pred_delta
from .metrics import renorm_airfoil, save_json
from .plotting import _decode_z
from .rollout import _case_order
from .utils import pick_device


def _cos_rows(a, b):
    af = a.flatten(1)
    bf = b.flatten(1)
    return ((af * bf).sum(1) / torch.clamp(af.norm(dim=1) * bf.norm(dim=1), min=1e-12)).detach().cpu().numpy()


def _xy_mse(ae, latent, target_xy, cfg):
    gen = renorm_airfoil(_decode_z(ae, latent, cfg)[0])
    tru = renorm_airfoil(target_xy)
    if gen is None or tru is None or gen.shape != tru.shape:
        return float("nan")
    return float(np.mean((gen - tru) ** 2))


def _finite_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _finite_median(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


@torch.no_grad()
def local_progress_metrics(ae, net, ddpm, ds, pairs, stats, cfg, device, max_samples=None):
    n_total = len(ds)
    if max_samples is not None and int(max_samples) < n_total:
        idx = np.linspace(0, n_total - 1, int(max_samples)).astype(int)
    else:
        idx = np.arange(n_total, dtype=int)
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    dp_norm_all = generate_pred_delta(net, ddpm, ds, cfg, device)
    dt_norm_all = torch.from_numpy(ds.delta_norm).to(device)
    dp = dp_norm_all * d_std + d_mean
    dt = dt_norm_all * d_std + d_mean
    cos_raw = _cos_rows(dp[idx], dt[idx])
    cos_norm = _cos_rows(dp_norm_all[idx], dt_norm_all[idx])
    mag_ratio = (
        dp[idx].flatten(1).norm(dim=1) / torch.clamp(dt[idx].flatten(1).norm(dim=1), min=1e-12)
    ).detach().cpu().numpy()
    true_l2 = dt[idx].flatten(1).norm(dim=1).detach().cpu().numpy()
    pred_l2 = dp[idx].flatten(1).norm(dim=1).detach().cpu().numpy()
    progress = ds.progress.reshape(-1)[idx]
    z_current = torch.from_numpy(ds.z_current).to(device)
    xy = np.full(len(idx), np.nan, dtype=np.float32)
    for j, i in enumerate(idx):
        xy[j] = _xy_mse(ae, (z_current[i:i + 1] + dp[i:i + 1]), pairs["next_airfoils_np"][i], cfg)
    return {
        "sample_indices": idx,
        "progress": progress,
        "xy_mse": xy,
        "cos_raw": cos_raw,
        "cos_norm": cos_norm,
        "magnitude_ratio": mag_ratio,
        "true_delta_l2": true_l2,
        "pred_delta_l2": pred_l2,
    }


def progress_bin_table(metrics):
    edges = np.asarray([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.000001], dtype=np.float32)
    rows = []
    progress = np.asarray(metrics["progress"], dtype=np.float32)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (progress >= lo) & (progress < hi)
        if not np.any(mask):
            continue
        rows.append({
            "progress_lo": float(lo),
            "progress_hi": float(min(hi, 1.0)),
            "n": int(np.sum(mask)),
            "xy_mse_mean": _finite_mean(metrics["xy_mse"][mask]),
            "xy_mse_median": _finite_median(metrics["xy_mse"][mask]),
            "cos_raw_median": _finite_median(metrics["cos_raw"][mask]),
            "cos_norm_median": _finite_median(metrics["cos_norm"][mask]),
            "magnitude_ratio_median": _finite_median(metrics["magnitude_ratio"][mask]),
            "true_delta_l2_median": _finite_median(metrics["true_delta_l2"][mask]),
            "pred_delta_l2_median": _finite_median(metrics["pred_delta_l2"][mask]),
        })
    return rows


def interval_metric_table(metrics, early_threshold=0.25):
    progress = np.asarray(metrics["progress"], dtype=np.float32)
    intervals = {
        "first25": progress <= float(early_threshold) + 1e-6,
        "after25": progress > float(early_threshold) + 1e-6,
        "all": np.ones(len(progress), dtype=bool),
    }
    rows = []
    for name, mask in intervals.items():
        if not np.any(mask):
            continue
        true_l2 = np.asarray(metrics["true_delta_l2"], dtype=np.float64)[mask]
        pred_l2 = np.asarray(metrics["pred_delta_l2"], dtype=np.float64)[mask]
        mag = np.asarray(metrics["magnitude_ratio"], dtype=np.float64)[mask]
        rows.append({
            "interval": name,
            "n": int(np.sum(mask)),
            "xy_mse_mean": _finite_mean(np.asarray(metrics["xy_mse"])[mask]),
            "xy_mse_median": _finite_median(np.asarray(metrics["xy_mse"])[mask]),
            "cos_raw_median": _finite_median(np.asarray(metrics["cos_raw"])[mask]),
            "cos_norm_median": _finite_median(np.asarray(metrics["cos_norm"])[mask]),
            "magnitude_ratio_mean": _finite_mean(mag),
            "magnitude_ratio_median": _finite_median(mag),
            "true_delta_l2_mean": _finite_mean(true_l2),
            "true_delta_l2_median": _finite_median(true_l2),
            "pred_delta_l2_mean": _finite_mean(pred_l2),
            "pred_delta_l2_median": _finite_median(pred_l2),
            "delta_l2_median_ratio": _finite_median(pred_l2) / max(_finite_median(true_l2), 1e-12),
        })
    return rows


@torch.no_grad()
def rollout_case_variant(ae, net, ddpm, idx_seq, pairs, ds, stats, cfg, device, ddim_steps=5,
                         delta_clip=0.075, early_threshold=0.25, early_scale=1.0,
                         teacher_force_early=False):
    g_mean = torch.as_tensor(stats["g_mean"], dtype=torch.float32, device=device)
    g_std = torch.as_tensor(stats["g_std"], dtype=torch.float32, device=device)
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    try:
        from .rollout import _step_rollout_order
        idx_seq = _step_rollout_order(idx_seq, pairs, cfg)
    except Exception:
        pass
    first = int(idx_seq[0])
    z = torch.as_tensor(pairs["z_current"][first], dtype=torch.float32, device=device).unsqueeze(0)
    z_initial = z.clone()
    grad0_raw = torch.as_tensor(pairs["grad_z"][first], dtype=torch.float32, device=device).unsqueeze(0)
    z_prev = z - grad0_raw
    z_prev2 = z_prev.clone()
    zc, npnts = z.shape[1], z.shape[2]
    step_rows = []
    for step in idx_seq:
        step = int(step)
        progress = float(ds.progress[step, 0])
        true_next_latent = torch.as_tensor(pairs["z_next"][step], dtype=torch.float32, device=device).unsqueeze(0)
        if teacher_force_early and progress <= early_threshold:
            z_prev2 = z_prev
            z_prev = z
            z = true_next_latent
        else:
            item = ds[step]
            c = item["c"].to(device).unsqueeze(0)
            alpha = item["alpha"].to(device).unsqueeze(0)
            if getattr(cfg, "gradient_mode", "prev_delta") == "bwd2":
                grad_raw = (3.0 * z - 4.0 * z_prev + z_prev2) / 2.0
            else:
                grad_raw = z - z_prev
            grad_norm = (grad_raw - g_mean) / g_std
            dn = ddpm.ddim_sample(
                net,
                (1, zc, npnts),
                grad_norm,
                z,
                c,
                alpha,
                num_steps=int(ddim_steps),
                z_initial=z_initial,
                z_from_initial=z - z_initial,
            )
            delta = dn * d_std + d_mean
            if progress <= early_threshold:
                delta = delta * float(early_scale)
            if delta_clip and delta_clip > 0.0:
                step_l2 = delta.flatten(1).norm(dim=1)
                scale = torch.clamp(delta_clip / (step_l2 + 1e-9), max=1.0).view(-1, *([1] * (delta.ndim - 1)))
                delta = delta * scale
            z_prev2 = z_prev
            z_prev = z
            z = z + delta
        step_rows.append({
            "progress": progress,
            "xy_mse_to_true_step": _xy_mse(ae, z, pairs["next_airfoils_np"][step], cfg),
        })
    true_final = np.asarray(pairs["next_airfoils_np"][int(idx_seq[-1])], dtype=np.float32)
    return z, true_final, step_rows


@torch.no_grad()
def rollout_variant_eval(ae, net, ddpm, ds, pairs, stats, cfg, device, variant, ddim_steps=5,
                         delta_clip=0.075, early_threshold=0.25, early_scale=1.0):
    order = _case_order(pairs)
    final_xy = []
    progress_values = []
    step_xy_values = []
    for cn in order:
        z_final, true_final, step_rows = rollout_case_variant(
            ae, net, ddpm, order[cn], pairs, ds, stats, cfg, device,
            ddim_steps=ddim_steps,
            delta_clip=delta_clip,
            early_threshold=early_threshold,
            early_scale=early_scale,
            teacher_force_early=(variant == "teacher_force_first25"),
        )
        final_xy.append(_xy_mse(ae, z_final, true_final, cfg))
        for row in step_rows:
            progress_values.append(row["progress"])
            step_xy_values.append(row["xy_mse_to_true_step"])
    final_xy = np.asarray(final_xy, dtype=np.float64)
    return {
        "variant": variant,
        "early_threshold": float(early_threshold),
        "early_scale": float(early_scale),
        "delta_clip": float(delta_clip),
        "n_cases": int(len(order)),
        "final_xy_mse_mean": _finite_mean(final_xy),
        "final_xy_mse_median": _finite_median(final_xy),
        "final_xy_mse_p90": float(np.nanpercentile(final_xy, 90)) if np.isfinite(final_xy).any() else float("nan"),
        "step_progress": progress_values,
        "step_xy_mse": step_xy_values,
    }


def write_csv(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_progress_table(rows, out_png):
    mids = np.asarray([0.5 * (r["progress_lo"] + r["progress_hi"]) for r in rows], dtype=np.float64)
    xy = np.asarray([r["xy_mse_mean"] for r in rows], dtype=np.float64)
    mag = np.asarray([r["magnitude_ratio_median"] for r in rows], dtype=np.float64)
    cos = np.asarray([r["cos_norm_median"] for r in rows], dtype=np.float64)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(mids, xy, "o-")
    ax[0].axvspan(0.0, 0.25, color="tomato", alpha=0.12)
    ax[0].set_title("local decoded XY MSE")
    ax[0].set_xlabel("progress")
    ax[0].set_ylabel("mean XY MSE")
    ax[1].plot(mids, mag, "o-")
    ax[1].axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax[1].axvspan(0.0, 0.25, color="tomato", alpha=0.12)
    ax[1].set_title("median magnitude ratio")
    ax[1].set_xlabel("progress")
    ax[2].plot(mids, cos, "o-")
    ax[2].axvspan(0.0, 0.25, color="tomato", alpha=0.12)
    ax[2].set_title("median cos_norm")
    ax[2].set_xlabel("progress")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_rollout_variants(rows, out_png):
    labels = [r["variant"] if r["variant"] != "early_scale" else f"scale {r['early_scale']:.2f}" for r in rows]
    vals = [r["final_xy_mse_mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(np.arange(len(rows)), vals, color="#1f77b4")
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("final rollout XY MSE mean")
    ax.set_title("Rollout variants focused on first 25% progress")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def rollout_progress_table(rollout_rows, early_threshold=0.25):
    edges = np.asarray([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.000001], dtype=np.float32)
    rows = []
    for row in rollout_rows:
        progress = np.asarray(row.get("step_progress", []), dtype=np.float32)
        xy = np.asarray(row.get("step_xy_mse", []), dtype=np.float64)
        if len(progress) == 0:
            continue
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (progress >= lo) & (progress < hi)
            if not np.any(mask):
                continue
            rows.append({
                "variant": row["variant"],
                "early_scale": float(row.get("early_scale", 1.0)),
                "progress_lo": float(lo),
                "progress_hi": float(min(hi, 1.0)),
                "progress_mid": float(0.5 * (lo + min(hi, 1.0))),
                "is_first25": bool(hi <= early_threshold + 1e-6),
                "n_steps": int(np.sum(mask)),
                "rollout_step_xy_mse_mean": _finite_mean(xy[mask]),
                "rollout_step_xy_mse_median": _finite_median(xy[mask]),
            })
    return rows


def plot_rollout_progress(rows, out_png):
    keep = []
    for row in rows:
        label = row["variant"] if row["variant"] != "early_scale" else f"early_scale={row['early_scale']:.2f}"
        if label in {"baseline", "teacher_force_first25", "early_scale=0.75"}:
            keep.append((label, row))
    labels = []
    for label, _ in keep:
        if label not in labels:
            labels.append(label)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = {"baseline": "#1f77b4", "teacher_force_first25": "#2ca02c", "early_scale=0.75": "#ff7f0e"}
    for label in labels:
        rs = [r for lab, r in keep if lab == label]
        rs = sorted(rs, key=lambda r: r["progress_mid"])
        ax.plot(
            [r["progress_mid"] for r in rs],
            [r["rollout_step_xy_mse_mean"] for r in rs],
            "o-",
            label=label,
            color=colors.get(label),
        )
    ax.axvspan(0.0, 0.25, color="tomato", alpha=0.12)
    ax.set_xlabel("normalized optimization progress")
    ax.set_ylabel("autoregressive step XY MSE mean")
    ax.set_title("Accumulation error during rollout, with first 25% isolated")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_interval_metrics(rows, out_png):
    intervals = [r["interval"] for r in rows]
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].bar(xs, [r["xy_mse_mean"] for r in rows], color="#1f77b4")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(intervals)
    ax[0].set_title("one-step decoded XY MSE")
    ax[0].set_ylabel("mean")
    ax[1].bar(xs, [r["cos_norm_median"] for r in rows], color="#9467bd")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(intervals)
    ax[1].set_title("direction")
    ax[1].set_ylabel("median cos_norm")
    ax[2].bar(xs, [r["magnitude_ratio_median"] for r in rows], color="#2ca02c")
    ax[2].axhline(1.0, color="k", linestyle="--", linewidth=1.0)
    ax[2].set_xticks(xs); ax[2].set_xticklabels(intervals)
    ax[2].set_title("magnitude")
    ax[2].set_ylabel("median pred/true L2")
    fig.suptitle("First25 one-step metrics vs later trajectory", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_samples", type=int, default=1024)
    parser.add_argument("--ddim_steps", type=int, default=5)
    parser.add_argument("--delta_clip", type=float, default=0.075)
    parser.add_argument("--early_threshold", type=float, default=0.25)
    args = parser.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag_first25"
    out.mkdir(parents=True, exist_ok=True)

    local = local_progress_metrics(ae, net, ddpm, ds, pairs, stats, cfg, device, max_samples=args.max_samples)
    bin_rows = progress_bin_table(local)
    interval_rows = interval_metric_table(local, early_threshold=args.early_threshold)
    write_csv(bin_rows, out / "first25_progress_bins.csv")
    write_csv(interval_rows, out / "first25_single_step_metrics.csv")
    plot_progress_table(bin_rows, out / "first25_progress_bins.png")
    plot_interval_metrics(interval_rows, out / "first25_single_step_metrics.png")

    rollout_rows = []
    rollout_rows.append(rollout_variant_eval(ae, net, ddpm, ds, pairs, stats, cfg, device, "baseline",
                                             ddim_steps=args.ddim_steps, delta_clip=args.delta_clip,
                                             early_threshold=args.early_threshold, early_scale=1.0))
    for scale in (0.50, 0.75, 1.25, 1.50):
        rollout_rows.append(rollout_variant_eval(ae, net, ddpm, ds, pairs, stats, cfg, device, "early_scale",
                                                 ddim_steps=args.ddim_steps, delta_clip=args.delta_clip,
                                                 early_threshold=args.early_threshold, early_scale=scale))
    rollout_rows.append(rollout_variant_eval(ae, net, ddpm, ds, pairs, stats, cfg, device, "teacher_force_first25",
                                             ddim_steps=args.ddim_steps, delta_clip=args.delta_clip,
                                             early_threshold=args.early_threshold, early_scale=1.0))
    compact_rows = [
        {k: v for k, v in row.items() if k not in {"step_progress", "step_xy_mse"}}
        for row in rollout_rows
    ]
    write_csv(compact_rows, out / "first25_rollout_variants.csv")
    plot_rollout_variants(compact_rows, out / "first25_rollout_variants.png")
    rollout_progress_rows = rollout_progress_table(rollout_rows, early_threshold=args.early_threshold)
    write_csv(rollout_progress_rows, out / "first25_rollout_accumulation.csv")
    plot_rollout_progress(rollout_progress_rows, out / "first25_rollout_accumulation.png")

    first25 = [r for r in bin_rows if r["progress_hi"] <= args.early_threshold + 1e-6]
    later = [r for r in bin_rows if r["progress_lo"] >= args.early_threshold - 1e-6]
    summary = {
        "definition": "first25 = progress <= 0.25; local metrics are teacher-forced one-step, rollout variants are autoregressive.",
        "local_first25": {
            "xy_mse_mean": _finite_mean([r["xy_mse_mean"] for r in first25]),
            "cos_norm_median": _finite_median([r["cos_norm_median"] for r in first25]),
            "magnitude_ratio_median": _finite_median([r["magnitude_ratio_median"] for r in first25]),
            "true_delta_l2_median": _finite_median([r["true_delta_l2_median"] for r in first25]),
        },
        "local_after25": {
            "xy_mse_mean": _finite_mean([r["xy_mse_mean"] for r in later]),
            "cos_norm_median": _finite_median([r["cos_norm_median"] for r in later]),
            "magnitude_ratio_median": _finite_median([r["magnitude_ratio_median"] for r in later]),
            "true_delta_l2_median": _finite_median([r["true_delta_l2_median"] for r in later]),
        },
        "single_step_interval_metrics": interval_rows,
        "progress_bins_csv": "first25_progress_bins.csv",
        "single_step_metrics_csv": "first25_single_step_metrics.csv",
        "single_step_metrics_plot": "first25_single_step_metrics.png",
        "rollout_variants": compact_rows,
        "rollout_accumulation_csv": "first25_rollout_accumulation.csv",
        "rollout_accumulation_plot": "first25_rollout_accumulation.png",
        "interpretation": "If teacher_force_first25 is much lower than baseline, early rollout errors dominate. If a scale variant is lower, early-step magnitude calibration can be used as a deployment-time fix candidate.",
    }
    save_json(summary, out / "first25_diagnosis.json")
    print(f"[first25] saved {out / 'first25_diagnosis.json'}")


if __name__ == "__main__":
    main()
