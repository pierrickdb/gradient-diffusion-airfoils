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
from .diag_first25 import local_progress_metrics, progress_bin_table
from .metrics import save_json
from .utils import pick_device


def finite_median(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def finite_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def write_csv(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bin_centers(rows):
    return np.asarray([0.5 * (r["progress_lo"] + r["progress_hi"]) for r in rows], dtype=np.float64)


def panel_line(ax, x, y, ylabel, title, ideal=None, log=False):
    ax.plot(x, y, "o-", color="#1f77b4", linewidth=2.0, markersize=5)
    ax.axvspan(0.0, 0.25, color="#d62728", alpha=0.12, label="first 25%")
    ax.axvline(0.25, color="#d62728", linestyle=":", linewidth=1.5)
    if ideal is not None:
        ax.axhline(ideal, color="black", linestyle="--", linewidth=1.0)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("normalized optimization progress")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)


def scatter_panel(ax, progress, y, ylabel, title, ideal=None, log=False):
    progress = np.asarray(progress, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    early = progress <= 0.25
    late = progress > 0.25
    ax.scatter(progress[late], y[late], s=10, alpha=0.22, color="#7f7f7f", label="after 25%")
    ax.scatter(progress[early], y[early], s=12, alpha=0.38, color="#d62728", label="first 25%")
    ax.axvspan(0.0, 0.25, color="#d62728", alpha=0.08)
    ax.axvline(0.25, color="#d62728", linestyle=":", linewidth=1.5)
    if ideal is not None:
        ax.axhline(ideal, color="black", linestyle="--", linewidth=1.0)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("normalized optimization progress")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)


def plot(metrics, rows, summary, out_png):
    mids = bin_centers(rows)
    cos = np.asarray([r["cos_norm_median"] for r in rows], dtype=np.float64)
    mag = np.asarray([r["magnitude_ratio_median"] for r in rows], dtype=np.float64)
    xy = np.asarray([r["xy_mse_mean"] for r in rows], dtype=np.float64)
    true_l2 = np.asarray([r["true_delta_l2_median"] for r in rows], dtype=np.float64)
    pred_l2 = np.asarray([r["pred_delta_l2_median"] for r in rows], dtype=np.float64)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.4))
    panel_line(
        ax[0, 0], mids, cos,
        "median cosine(pred delta, true delta)",
        "Direction quality by progress",
        ideal=1.0,
    )
    panel_line(
        ax[0, 1], mids, mag,
        "median ||pred delta|| / ||true delta||",
        "Magnitude calibration by progress",
        ideal=1.0,
    )
    ax[1, 0].plot(mids, true_l2, "o-", color="#2ca02c", linewidth=2.0, label="true delta")
    ax[1, 0].plot(mids, pred_l2, "o-", color="#ff7f0e", linewidth=2.0, label="pred delta")
    ax[1, 0].axvspan(0.0, 0.25, color="#d62728", alpha=0.12)
    ax[1, 0].axvline(0.25, color="#d62728", linestyle=":", linewidth=1.5)
    ax[1, 0].set_xlabel("normalized optimization progress")
    ax[1, 0].set_ylabel("median latent delta L2")
    ax[1, 0].set_title("True vs predicted step size")
    ax[1, 0].legend()
    ax[1, 0].grid(alpha=0.25)
    panel_line(
        ax[1, 1], mids, xy,
        "mean decoded XY MSE",
        "One-step decoded error by progress",
        log=True,
    )
    fig.suptitle(
        "Why the first 25% are hard: direction and magnitude on real test pairs\n"
        f"first25 cos={summary['first25']['cos_norm_median']:.3f}, mag={summary['first25']['magnitude_ratio_median']:.3f}, "
        f"xy={summary['first25']['xy_mse_mean']:.3e} | "
        f"after25 cos={summary['after25']['cos_norm_median']:.3f}, mag={summary['after25']['magnitude_ratio_median']:.3f}, "
        f"xy={summary['after25']['xy_mse_mean']:.3e}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    scatter_png = out_png.with_name(out_png.stem + "_scatter.png")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    progress = metrics["progress"]
    scatter_panel(ax[0], progress, metrics["cos_norm"], "cosine", "Direction per sampled pair", ideal=1.0)
    scatter_panel(ax[1], progress, metrics["magnitude_ratio"], "magnitude ratio", "Magnitude per sampled pair", ideal=1.0)
    scatter_panel(ax[2], progress, metrics["xy_mse"], "decoded XY MSE", "One-step error per sampled pair", log=True)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(scatter_png, dpi=220)
    plt.close(fig)


def summarize(metrics, rows, threshold):
    progress = np.asarray(metrics["progress"], dtype=np.float64)
    early = progress <= threshold
    later = progress > threshold
    def block(mask):
        return {
            "n": int(np.sum(mask)),
            "xy_mse_mean": finite_mean(np.asarray(metrics["xy_mse"])[mask]),
            "xy_mse_median": finite_median(np.asarray(metrics["xy_mse"])[mask]),
            "cos_norm_median": finite_median(np.asarray(metrics["cos_norm"])[mask]),
            "cos_raw_median": finite_median(np.asarray(metrics["cos_raw"])[mask]),
            "magnitude_ratio_median": finite_median(np.asarray(metrics["magnitude_ratio"])[mask]),
            "true_delta_l2_median": finite_median(np.asarray(metrics["true_delta_l2"])[mask]),
            "pred_delta_l2_median": finite_median(np.asarray(metrics["pred_delta_l2"])[mask]),
        }
    early_block = block(early)
    later_block = block(later)
    return {
        "definition": "All values are computed from real test trajectory pairs with the trained checkpoint; no retraining.",
        "early_threshold": float(threshold),
        "first25": early_block,
        "after25": later_block,
        "ratios_first25_over_after25": {
            "xy_mse_mean": early_block["xy_mse_mean"] / max(later_block["xy_mse_mean"], 1e-12),
            "cos_norm_median": early_block["cos_norm_median"] / max(later_block["cos_norm_median"], 1e-12),
            "magnitude_ratio_median": early_block["magnitude_ratio_median"] / max(later_block["magnitude_ratio_median"], 1e-12),
            "true_delta_l2_median": early_block["true_delta_l2_median"] / max(later_block["true_delta_l2_median"], 1e-12),
        },
        "progress_bins": rows,
        "interpretation": "If first25 cosine is lower, the early bottleneck is direction/state. If magnitude ratio is far from 1, it is magnitude calibration. XY-MSE shows the decoded consequence.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_samples", type=int, default=1024)
    parser.add_argument("--early_threshold", type=float, default=0.25)
    args = parser.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag_first25_direction_magnitude"
    out.mkdir(parents=True, exist_ok=True)

    metrics = local_progress_metrics(ae, net, ddpm, ds, pairs, stats, cfg, device, max_samples=args.max_samples)
    rows = progress_bin_table(metrics)
    summary = summarize(metrics, rows, args.early_threshold)

    write_csv(rows, out / "first25_direction_magnitude_bins.csv")
    save_json(summary, out / "first25_direction_magnitude_summary.json")
    plot(metrics, rows, summary, out / "first25_direction_magnitude.png")

    print(f"[first25-dir-mag] plot={out / 'first25_direction_magnitude.png'}")
    print(f"[first25-dir-mag] scatter={out / 'first25_direction_magnitude_scatter.png'}")
    print(f"[first25-dir-mag] summary={out / 'first25_direction_magnitude_summary.json'}")
    print(
        "[first25-dir-mag] "
        f"first25 xy={summary['first25']['xy_mse_mean']:.3e} "
        f"cos={summary['first25']['cos_norm_median']:.3f} "
        f"mag={summary['first25']['magnitude_ratio_median']:.3f} | "
        f"after25 xy={summary['after25']['xy_mse_mean']:.3e} "
        f"cos={summary['after25']['cos_norm_median']:.3f} "
        f"mag={summary['after25']['magnitude_ratio_median']:.3f}"
    )


if __name__ == "__main__":
    main()
