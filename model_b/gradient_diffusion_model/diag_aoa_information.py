from __future__ import annotations

import argparse
import json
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

from .config import Config, config_from_checkpoint_dict
from .dataset import load_raw_splits
from .metrics import save_json
from .train import load_ae, prepare_split
from .utils import pick_device


def load_cfg_from_checkpoint(checkpoint, device, data_dir=None, ae_checkpoint=None):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = config_from_checkpoint_dict(ckpt.get("config", {}))
    if data_dir:
        cfg.data_dir = data_dir
    if ae_checkpoint:
        cfg.ae_checkpoint = ae_checkpoint
    cfg.device = str(device)
    return cfg


def flatten(x):
    return np.asarray(x, dtype=np.float32).reshape(len(x), -1)


def make_targets(pairs):
    alpha_current = flatten(pairs["alpha_current_np"]).reshape(-1)
    alpha_next = flatten(pairs["alpha_np"]).reshape(-1)
    return {
        "alpha_next": alpha_next.astype(np.float32),
        "delta_alpha": (alpha_next - alpha_current).astype(np.float32),
        "alpha_current": alpha_current.astype(np.float32),
    }


def make_feature_sets(pairs):
    zc = flatten(pairs["z_current"])
    zn = flatten(pairs["z_next"])
    dz = zn - zc
    grad = flatten(pairs["grad_z"])
    c = flatten(pairs["conditions_np"])
    ac = flatten(pairs["alpha_current_np"])
    progress = flatten(pairs["progress_np"])
    return {
        "conditions": c,
        "conditions_alpha_current": np.concatenate([c, ac], axis=1),
        "z_current": zc,
        "z_next_oracle": zn,
        "delta_z_oracle": dz,
        "grad_z": grad,
        "z_current_grad": np.concatenate([zc, grad], axis=1),
        "full_deployable": np.concatenate([zc, grad, c, ac, progress], axis=1),
        "full_oracle_next": np.concatenate([zn, dz, c, ac, progress], axis=1),
    }


def standardize_train_apply(xtr, xte):
    mean = xtr.mean(axis=0, keepdims=True)
    std = xtr.std(axis=0, keepdims=True) + 1e-6
    return (xtr - mean) / std, (xte - mean) / std


def ridge_fit_predict(xtr, ytr, xte, ridge=1e-2):
    xtr = np.asarray(xtr, dtype=np.float64)
    xte = np.asarray(xte, dtype=np.float64)
    ytr = np.asarray(ytr, dtype=np.float64)
    xtr, xte = standardize_train_apply(xtr, xte)
    y_mean = float(ytr.mean())
    yc = ytr - y_mean
    xtr_i = np.concatenate([xtr, np.ones((len(xtr), 1), dtype=np.float64)], axis=1)
    xte_i = np.concatenate([xte, np.ones((len(xte), 1), dtype=np.float64)], axis=1)
    reg = np.eye(xtr_i.shape[1], dtype=np.float64) * float(ridge)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xtr_i.T @ xtr_i + reg, xtr_i.T @ yc)
    return (xte_i @ w + y_mean).astype(np.float32)


def metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    err = pred - true
    corr = float(np.corrcoef(pred, true)[0, 1]) if len(true) > 1 and np.std(pred) > 0 and np.std(true) > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "corr": corr,
        "pred_std": float(np.std(pred)),
        "true_std": float(np.std(true)),
    }


def final_case_metrics_from_delta(pred_delta, pairs):
    case = np.asarray(pairs["case_nums_np"])
    slc = np.asarray(pairs["slice_curr_np"])
    a_cur = np.asarray(pairs["alpha_current_np"], dtype=np.float64).reshape(-1)
    a_next = np.asarray(pairs["alpha_np"], dtype=np.float64).reshape(-1)
    pred_final = []
    true_final = []
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]
        idx = idx[np.argsort(slc[idx])]
        pred_final.append(float(a_cur[idx[0]] + np.sum(pred_delta[idx])))
        true_final.append(float(a_next[idx[-1]]))
    out = metrics(np.asarray(pred_final), np.asarray(true_final))
    out["n_cases"] = int(len(pred_final))
    return out


def plot_results(rows, out_png):
    labels = [r["feature_set"] for r in rows]
    x = np.arange(len(rows))
    mae_next = [r["alpha_next"]["mae"] for r in rows]
    mae_delta = [r["delta_alpha"]["mae"] for r in rows]
    corr_delta = [r["delta_alpha"]["corr"] for r in rows]
    final_mae = [r["final_from_delta"]["mae"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    ax[0].bar(x - 0.18, mae_next, width=0.36, label="alpha_next")
    ax[0].bar(x + 0.18, mae_delta, width=0.36, label="delta_alpha")
    ax[0].set_ylabel("test MAE [deg]")
    ax[0].set_title("Linear probe MAE")
    ax[0].legend()
    ax[1].bar(x, corr_delta, color="#2ca02c")
    ax[1].set_ylabel("corr")
    ax[1].set_title("Delta-AoA correlation")
    ax[1].axhline(0.0, color="black", linewidth=1)
    ax[2].bar(x, final_mae, color="#ff7f0e")
    ax[2].set_ylabel("final AoA MAE [deg]")
    ax[2].set_title("Accumulated final AoA from delta probe")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=35, ha="right")
        a.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--aoa_head", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--ae_checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ridge", type=float, default=1e-2)
    args = parser.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg = load_cfg_from_checkpoint(args.checkpoint, device, args.data_dir, args.ae_checkpoint)
    ae = load_ae(cfg, device)
    (df_tr, af_tr), (df_va, af_va), (df_te, af_te) = load_raw_splits(cfg.data_dir)
    tr = prepare_split(df_tr, af_tr, ae, cfg, device)
    te = prepare_split(df_te, af_te, ae, cfg, device)
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag_aoa_information"
    out.mkdir(parents=True, exist_ok=True)

    ftr = make_feature_sets(tr)
    fte = make_feature_sets(te)
    ytr = make_targets(tr)
    yte = make_targets(te)

    rows = []
    for name in ftr:
        pred_next = ridge_fit_predict(ftr[name], ytr["alpha_next"], fte[name], args.ridge)
        pred_delta = ridge_fit_predict(ftr[name], ytr["delta_alpha"], fte[name], args.ridge)
        rows.append({
            "feature_set": name,
            "n_features": int(ftr[name].shape[1]),
            "alpha_next": metrics(pred_next, yte["alpha_next"]),
            "delta_alpha": metrics(pred_delta, yte["delta_alpha"]),
            "final_from_delta": final_case_metrics_from_delta(pred_delta, te),
        })

    head_metrics = None
    aoa_head = Path(args.aoa_head) if args.aoa_head else Path(args.checkpoint).resolve().parent / "aoa_head.pt"
    if aoa_head.exists():
        from .aoa import load_aoa_head, aoa_metrics_for_pairs
        head, st = load_aoa_head(aoa_head, device)
        head_metrics = aoa_metrics_for_pairs(head, st, te, device)

    best_alpha_next = min(rows, key=lambda r: r["alpha_next"]["mae"])
    best_delta = min(rows, key=lambda r: r["delta_alpha"]["mae"])
    best_final = min(rows, key=lambda r: r["final_from_delta"]["mae"])
    result = {
        "checkpoint": str(args.checkpoint),
        "aoa_head": str(aoa_head) if aoa_head.exists() else None,
        "definition": {
            "deployable_features": "features that are available at the current step: z_current, grad_z, conditions, alpha_current, progress",
            "oracle_features": "z_next and delta_z use the target next geometry; these test how much AoA is encoded in the AE latent, not deployment feasibility.",
            "probe": f"closed-form ridge regression, ridge={args.ridge}",
        },
        "rows": rows,
        "best_alpha_next_probe": best_alpha_next,
        "best_delta_alpha_probe": best_delta,
        "best_final_from_delta_probe": best_final,
        "trained_aoa_head_metrics": head_metrics,
        "interpretation": [
            "If z_current or z_current_grad beats conditions_alpha_current, AoA-relevant information is encoded in the current AE latent.",
            "If z_next_oracle or delta_z_oracle is much better than deployable features, AoA is encoded in the target geometry but not available strongly enough from the current state.",
            "If a simple full_deployable ridge probe beats the trained AoA head, the separate AoA head/sampler is the bottleneck rather than information availability.",
        ],
    }
    save_json(result, out / "aoa_information_diagnosis.json")
    plot_results(rows, out / "aoa_information_probes.png")

    print("[aoa-info] feature_set".ljust(32) + " alpha_next_mae  delta_mae  delta_corr  final_mae")
    for r in rows:
        print(
            f"[aoa-info] {r['feature_set']:<20} "
            f"{r['alpha_next']['mae']:14.3f} "
            f"{r['delta_alpha']['mae']:10.3f} "
            f"{r['delta_alpha']['corr']:11.3f} "
            f"{r['final_from_delta']['mae']:10.3f}"
        )
    if head_metrics:
        print(
            "[aoa-info] trained_head".ljust(32)
            + f" {'NA':>14} "
            + f"{head_metrics.get('aoa_one_step_mae', float('nan')):10.3f} "
            + f"{head_metrics.get('aoa_one_step_corr', float('nan')):11.3f} "
            + f"{head_metrics.get('aoa_mae', float('nan')):10.3f}"
        )
    print(f"[aoa-info] saved {out / 'aoa_information_diagnosis.json'}")
    print(f"[aoa-info] plot  {out / 'aoa_information_probes.png'}")


if __name__ == "__main__":
    main()
