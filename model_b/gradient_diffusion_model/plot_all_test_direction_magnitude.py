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
from .metrics import save_json
from .rollout import _case_order, _step_rollout_order
from .utils import pick_device


def finite_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def finite_median(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def write_csv(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _cos_rows(a, b):
    af = a.flatten(1)
    bf = b.flatten(1)
    return ((af * bf).sum(1) / torch.clamp(af.norm(dim=1) * bf.norm(dim=1), min=1e-12)).detach().cpu().numpy()


def _cos_pair_np(a, b):
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    den = max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12)
    return float(np.dot(af, bf) / den)


def build_rows(ds, pairs, cfg, dp, dt):
    case_order = _case_order(pairs)
    case_nums = np.asarray(pairs["case_nums_np"])
    slice_curr = np.asarray(pairs["slice_curr_np"])
    slice_next = np.asarray(pairs["slice_next_np"])

    true_l2 = dt.flatten(1).norm(dim=1).detach().cpu().numpy()
    pred_l2 = dp.flatten(1).norm(dim=1).detach().cpu().numpy()
    cos = _cos_rows(dp, dt)
    ratio = pred_l2 / np.maximum(true_l2, 1e-12)

    rows = []
    for case_num, idx_seq in case_order.items():
        idx_seq = _step_rollout_order(idx_seq, pairs, cfg)
        denom = max(len(idx_seq) - 1, 1)
        prev_idx = None
        for pos, idx in enumerate(idx_seq):
            idx = int(idx)
            if prev_idx is None:
                true_turn_cosine = float("nan")
                pred_turn_cosine = float("nan")
            else:
                true_turn_cosine = _cos_pair_np(dt[idx].detach().cpu().numpy(), dt[prev_idx].detach().cpu().numpy())
                pred_turn_cosine = _cos_pair_np(dp[idx].detach().cpu().numpy(), dp[prev_idx].detach().cpu().numpy())
            rows.append({
                "case_num": int(case_nums[idx]),
                "step_pos": int(pos),
                "n_steps": int(len(idx_seq)),
                "x_trajectory": float(pos / denom),
                "slice_curr": int(slice_curr[idx]),
                "slice_next": int(slice_next[idx]),
                "dataset_progress": float(np.asarray(ds.progress).reshape(-1)[idx]),
                "true_delta_l2": float(true_l2[idx]),
                "pred_delta_l2": float(pred_l2[idx]),
                "magnitude_ratio": float(ratio[idx]),
                "direction_cosine": float(cos[idx]),
                "true_turn_cosine": true_turn_cosine,
                "pred_turn_cosine": pred_turn_cosine,
            })
            prev_idx = idx
    return rows


def binned_rows(rows, n_bins):
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    out = []
    x = np.asarray([r["x_trajectory"] for r in rows], dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if i == len(edges) - 2:
            mask = (x >= lo) & (x <= hi)
        else:
            mask = (x >= lo) & (x < hi)
        vals = [rows[j] for j in np.where(mask)[0]]
        if not vals:
            continue
        out.append({
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "bin_center": float(0.5 * (lo + hi)),
            "n": int(len(vals)),
            "true_delta_l2_median": finite_median([r["true_delta_l2"] for r in vals]),
            "pred_delta_l2_median": finite_median([r["pred_delta_l2"] for r in vals]),
            "magnitude_ratio_median": finite_median([r["magnitude_ratio"] for r in vals]),
            "direction_cosine_median": finite_median([r["direction_cosine"] for r in vals]),
            "direction_cosine_mean": finite_mean([r["direction_cosine"] for r in vals]),
            "true_turn_cosine_median": finite_median([r["true_turn_cosine"] for r in vals]),
            "pred_turn_cosine_median": finite_median([r["pred_turn_cosine"] for r in vals]),
            "turn_cosine_abs_gap_median": finite_median([
                abs(r["pred_turn_cosine"] - r["true_turn_cosine"])
                for r in vals
                if np.isfinite(r["pred_turn_cosine"]) and np.isfinite(r["true_turn_cosine"])
            ]),
        })
    return out


def _plot_case_traces(ax, rows, y_key, color, alpha=0.14):
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_num"], []).append(row)
    for case_rows in by_case.values():
        case_rows = sorted(case_rows, key=lambda r: r["x_trajectory"])
        x = [r["x_trajectory"] for r in case_rows]
        y = [r[y_key] for r in case_rows]
        ax.plot(x, y, color=color, alpha=alpha, linewidth=0.8)


def plot_magnitude(rows, bins, out_png):
    x = np.asarray([r["bin_center"] for r in bins], dtype=np.float64)
    width = 0.86 / max(len(bins), 1)
    true_med = np.asarray([r["true_delta_l2_median"] for r in bins], dtype=np.float64)
    pred_med = np.asarray([r["pred_delta_l2_median"] for r in bins], dtype=np.float64)
    underprediction = max(0.0, 100.0 * (1.0 - finite_median([r["magnitude_ratio"] for r in rows])))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x, true_med, width=width, color="#b7b7b7", edgecolor="#7a7a7a", linewidth=0.5,
           label="true magnitude median")
    _plot_case_traces(ax, rows, "pred_delta_l2", "#7b3294")
    ax.plot(x, pred_med, "o-", color="#7b3294", linewidth=2.2, markersize=4.5,
            label=f"pred magnitude median ({underprediction:.1f}% underprediction)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("trajectory progress per test case")
    ax.set_ylabel("latent delta magnitude (L2)")
    ax.set_title("All test trajectories: true vs predicted magnitude")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_direction(rows, bins, out_png):
    x = np.asarray([r["bin_center"] for r in bins], dtype=np.float64)
    width = 0.86 / max(len(bins), 1)
    true_med = np.asarray([r["true_turn_cosine_median"] for r in bins], dtype=np.float64)
    pred_med = np.asarray([r["pred_turn_cosine_median"] for r in bins], dtype=np.float64)
    turn_gap = finite_median([
        abs(r["pred_turn_cosine"] - r["true_turn_cosine"])
        for r in rows
        if np.isfinite(r["pred_turn_cosine"]) and np.isfinite(r["true_turn_cosine"])
    ])

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x, true_med, width=width, color="#b7b7b7", edgecolor="#7a7a7a", linewidth=0.5,
           label="true turn cosine median")
    _plot_case_traces(ax, rows, "pred_turn_cosine", "#7b3294", alpha=0.16)
    ax.plot(x, pred_med, "o-", color="#7b3294", linewidth=2.2, markersize=4.5,
            label=f"pred turn cosine median (median abs gap {turn_gap:.2f})")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("trajectory progress per test case")
    ax.set_ylabel("cosine between consecutive Step5 deltas")
    ax.set_title("All test trajectories: true vs predicted direction changes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def summarize(rows, bins):
    return {
        "definition": {
            "x_trajectory": "step position within each test trajectory, normalized from 0 to 1 after Step5 rollout-order subsampling",
            "magnitude": "raw latent delta L2; gray bars are true target-delta medians, orange is model-predicted delta",
            "direction": "turn cosine between consecutive raw latent Step5 deltas: cos(delta_t, delta_t-1). Gray bars use true deltas; purple line uses predicted deltas.",
            "direction_cosine": "cosine(predicted raw latent delta, true raw latent delta) for the same step; retained in CSV/summary for reference",
        },
        "n_test_trajectories": int(len({r["case_num"] for r in rows})),
        "n_test_steps": int(len(rows)),
        "all_steps": {
            "true_delta_l2_median": finite_median([r["true_delta_l2"] for r in rows]),
            "pred_delta_l2_median": finite_median([r["pred_delta_l2"] for r in rows]),
            "magnitude_ratio_median": finite_median([r["magnitude_ratio"] for r in rows]),
            "direction_cosine_median": finite_median([r["direction_cosine"] for r in rows]),
            "direction_cosine_mean": finite_mean([r["direction_cosine"] for r in rows]),
            "true_turn_cosine_median": finite_median([r["true_turn_cosine"] for r in rows]),
            "pred_turn_cosine_median": finite_median([r["pred_turn_cosine"] for r in rows]),
            "turn_cosine_abs_gap_median": finite_median([
                abs(r["pred_turn_cosine"] - r["true_turn_cosine"])
                for r in rows
                if np.isfinite(r["pred_turn_cosine"]) and np.isfinite(r["true_turn_cosine"])
            ]),
        },
        "first_half": {
            "magnitude_ratio_median": finite_median([r["magnitude_ratio"] for r in rows if r["x_trajectory"] <= 0.5]),
            "direction_cosine_median": finite_median([r["direction_cosine"] for r in rows if r["x_trajectory"] <= 0.5]),
            "true_turn_cosine_median": finite_median([r["true_turn_cosine"] for r in rows if r["x_trajectory"] <= 0.5]),
            "pred_turn_cosine_median": finite_median([r["pred_turn_cosine"] for r in rows if r["x_trajectory"] <= 0.5]),
        },
        "second_half": {
            "magnitude_ratio_median": finite_median([r["magnitude_ratio"] for r in rows if r["x_trajectory"] > 0.5]),
            "direction_cosine_median": finite_median([r["direction_cosine"] for r in rows if r["x_trajectory"] > 0.5]),
            "true_turn_cosine_median": finite_median([r["true_turn_cosine"] for r in rows if r["x_trajectory"] > 0.5]),
            "pred_turn_cosine_median": finite_median([r["pred_turn_cosine"] for r in rows if r["x_trajectory"] > 0.5]),
        },
        "progress_bins": bins,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--ae_checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--eval_n_avg", type=int, default=None,
                        help="override cfg.eval_n_avg for faster local plotting; checkpoint default is used when omitted")
    parser.add_argument("--eval_ddim_steps", type=int, default=None,
                        help="override cfg.eval_ddim_steps for faster local plotting; checkpoint default is used when omitted")
    args = parser.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(
        args.checkpoint,
        device,
        data_dir=args.data_dir,
        ae_checkpoint=args.ae_checkpoint,
    )
    if args.eval_n_avg is not None:
        cfg.eval_n_avg = int(args.eval_n_avg)
    if args.eval_ddim_steps is not None:
        cfg.eval_ddim_steps = int(args.eval_ddim_steps)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag_all_test_direction_magnitude"
    out.mkdir(parents=True, exist_ok=True)

    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    dp_norm = generate_pred_delta(net, ddpm, ds, cfg, device, batch_size=args.batch_size)
    dt_norm = torch.from_numpy(ds.delta_norm).to(device)
    dp = dp_norm * d_std + d_mean
    dt = dt_norm * d_std + d_mean

    rows = build_rows(ds, pairs, cfg, dp, dt)
    bins = binned_rows(rows, args.bins)
    summary = summarize(rows, bins)

    write_csv(rows, out / "all_test_direction_magnitude_steps.csv")
    write_csv(bins, out / "all_test_direction_magnitude_bins.csv")
    save_json(summary, out / "all_test_direction_magnitude_summary.json")
    plot_magnitude(rows, bins, out / "all_test_trajectories_magnitude.png")
    plot_direction(rows, bins, out / "all_test_trajectories_direction.png")

    print(f"[all-test-dir-mag] magnitude={out / 'all_test_trajectories_magnitude.png'}")
    print(f"[all-test-dir-mag] direction={out / 'all_test_trajectories_direction.png'}")
    print(f"[all-test-dir-mag] summary={out / 'all_test_direction_magnitude_summary.json'}")
    print(
        "[all-test-dir-mag] "
        f"n_cases={summary['n_test_trajectories']} n_steps={summary['n_test_steps']} "
        f"mag_ratio_median={summary['all_steps']['magnitude_ratio_median']:.3f} "
        f"direction_cos_median={summary['all_steps']['direction_cosine_median']:.3f}"
    )


if __name__ == "__main__":
    main()
