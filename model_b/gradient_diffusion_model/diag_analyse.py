"""Single-step diagnostic analysis for the gradient delta_z DDPM.

Loads a trained checkppoint (best.pt) — NO retraining — and runs a diagnostic
suite to understand *why* the single-step delta predictions are imperfect.
Mirrors the magnitude / direction / conditioning diagnostics of
model_b (debug_delta_learning.py) and adds the items from our plan:

  MODEL-level (need the trained UNet):
    A  per-timestep noise-prediction loss  (which noise levels are under-learned)
    B  magnitude + direction of the generated step vs the true step
    C  conditioning sensitivity (shuffle c / grad / z_current -> does it matter?)
    D  sample diversity per condition       (mode collapse / determinism)
    E  error vs step magnitude               (which steps are hard)
    F  dispersion / exposure-bias proxy      (std(pred) vs std(true))

  DATA-level (no UNet, task well-posedness — from model_b debug_delta_learning):
    G1 linear predictability of delta from conditions (R^2)
    G2 delta SNR vs diffusion noise floor
    G3 K-NN delta coherence (similar conditions -> similar deltas?)

Run:
    python -m gradient_diffusion_model.diag_analyse \
        --checkpoint outputs/gradient_ddpm_cp128_frac100/best.pt \
        --out outputs/gradient_ddpm_cp128_frac100/diag --max_samples 256
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots
    plt.style.use("science")
except Exception:
    pass

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .config import Config, config_from_checkpoint_dict
from .utils import pick_device
from .unet import SimpleGradientUNet1D
from .diffusion import DDPM
from .dataset import load_raw_splits, GradientTrajectoryDataset
from .metrics import renorm_airfoil, shape_distance
from .train import load_ae, prepare_split

def load_from_checkpoint(checkpoint, device, data_dir=None, ae_checkpoint=None):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = config_from_checkpoint_dict(ckpt.get("config", {}))
    if data_dir:
        cfg.data_dir = data_dir
    if ae_checkpoint:
        cfg.ae_checkpoint = ae_checkpoint
    cfg.device = str(device)
    ae = load_ae(cfg, device)
    z_channels, n_points = ckpt["z_shape"]
    net = SimpleGradientUNet1D(
        z_channels,
        n_points,
        cfg.cond_dim,
        cfg.alpha_dim,
        cfg.base_channels,
        cfg.time_dim,
        self_condition=getattr(cfg, "self_condition", False),
        use_z_initial_condition=getattr(cfg, "use_z_initial_condition", False),
        use_z_from_initial_condition=getattr(cfg, "use_z_from_initial_condition", False),
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    stats = ckpt["stats"]

    ddpm = DDPM(cfg.timesteps, cfg.beta_start, cfg.beta_end, device=device,
                prediction_type=getattr(cfg, "prediction_type", "epsilon"),
                delta_mean=stats["d_mean"], delta_std=stats["d_std"],
                grad_mean=stats.get("g_mean"), grad_std=stats.get("g_std"),
                direction_loss_weight=getattr(cfg, "direction_loss_weight", 0.0),
                direction_loss_progress_max=getattr(cfg, "direction_loss_progress_max", None),
                direction_loss_delta_waviness_positive_only=getattr(cfg, "direction_loss_delta_waviness_positive_only", False),
                direction_vector_loss_weight=getattr(cfg, "direction_vector_loss_weight", 0.0),
                direction_vector_loss_progress_max=getattr(cfg, "direction_vector_loss_progress_max", None),
                self_condition=getattr(cfg, "self_condition", False),
                self_condition_prob=getattr(cfg, "self_condition_prob", 0.5),
                log_mag_loss_weight=getattr(cfg, "log_mag_loss_weight", 0.0),
                delta_l2_weight_power=getattr(cfg, "delta_l2_weight_power", 0.0),
                delta_l2_weight_progress_max=getattr(cfg, "delta_l2_weight_progress_max", None),
                delta_l2_weight_clip=getattr(cfg, "delta_l2_weight_clip", (1.0, 6.0)),
                state_aug_prob=getattr(cfg, "state_aug_prob", 0.0),
                state_aug_std=getattr(cfg, "state_aug_std", 0.0),
                state_aug_progress_max=getattr(cfg, "state_aug_progress_max", None))
    (_, _), (_, _), (df_test, af_test) = load_raw_splits(cfg.data_dir)
    test_pairs = prepare_split(df_test, af_test, ae, cfg, device)
    test_ds = GradientTrajectoryDataset(test_pairs, stats=stats,
                                        use_progress_condition=getattr(cfg, "use_progress_condition", False))
    return cfg, ae, net, ddpm, stats, test_ds, test_pairs

def _batch(ds, idxs, device):
    return {k: torch.stack([ds[i][k] for i in idxs]).to(device)
            for k in ["delta", "grad", "z_current", "c", "alpha", "z_initial", "z_from_initial"]}

def _cos(a, b, eps=1e-12):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    num = (a * b).sum(1)
    den = torch.clamp(a.norm(dim=1) * b.norm(dim=1), min=eps)
    return (num / den).cpu().numpy()

@torch.no_grad()
def diag_per_timestep_loss(net, ddpm, ds, device, out_dir, n_t=25, max_samples=1024, seed=0):
    torch.manual_seed(seed)
    n = min(max_samples, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(int)
    b = _batch(ds, idxs, device)
    delta0 = b["delta"]
    ts = np.linspace(0, ddpm.timesteps - 1, n_t).astype(int)
    losses, snr_losses = [], []
    for t in ts:
        tt = torch.full((delta0.shape[0],), int(t), device=device, dtype=torch.long)
        x_t, noise = ddpm.q_sample(delta0, tt)
        pred = net(
            x_t,
            b["grad"],
            b["z_current"],
            b["c"],
            b["alpha"],
            tt,
            z_initial=b["z_initial"],
            z_from_initial=b["z_from_initial"],
        )

        target = delta0 if getattr(ddpm, "prediction_type", "epsilon") == "x0" else noise
        l = F.mse_loss(pred, target).item()
        a_bar = float(ddpm.alpha_bars[int(t)])
        snr = a_bar / max(1.0 - a_bar, 1e-8)
        losses.append(l)
        snr_losses.append(l * min(snr, 5.0))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ts, losses, "o-"); ax[0].set_xlabel("timestep t"); ax[0].set_ylabel("eps MSE")
    ax[0].set_title("A. per-timestep noise loss"); ax[0].grid(alpha=0.3)
    ax[1].plot(ts, snr_losses, "o-", color="tomato"); ax[1].set_xlabel("timestep t")
    ax[1].set_ylabel("min-SNR weighted loss"); ax[1].set_title("A. SNR-weighted"); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_dir / "A_per_timestep_loss.png", dpi=200); plt.close(fig)
    worst_t = int(ts[int(np.argmax(losses))])
    return {"timesteps": ts.tolist(), "eps_mse": losses, "worst_t": worst_t,
            "mean_eps_mse": float(np.mean(losses))}

@torch.no_grad()
def diag_magnitude_direction(net, ddpm, ae, ds, pairs, stats, cfg, device, out_dir,
                             max_samples=256, seed=42):
    torch.manual_seed(seed)
    n = min(max_samples, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(int)
    b = _batch(ds, idxs, device)
    zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)

    delta_pred_norm = ddpm.sample(
        net,
        (n, zc, npnts),
        b["grad"],
        b["z_current"],
        b["c"],
        b["alpha"],
        z_initial=b["z_initial"],
        z_from_initial=b["z_from_initial"],
    )
    delta_pred = delta_pred_norm * d_std + d_mean
    delta_true = b["delta"] * d_std + d_mean
    mag_ratio = (delta_pred.reshape(n, -1).norm(dim=1) /
                 torch.clamp(delta_true.reshape(n, -1).norm(dim=1), min=1e-12)).cpu().numpy()
    cos = _cos(delta_pred, delta_true)
    cos_norm = _cos(delta_pred_norm, b["delta"])
    true_l2 = delta_true.reshape(n, -1).norm(dim=1).cpu().numpy()

    z_pred = b["z_current"] + delta_pred
    decoded = _decode(ae, z_pred, cfg)
    target = pairs["next_airfoils_np"][idxs]
    xy_mse = np.full(n, np.nan, np.float32)
    for i in range(n):
        g = renorm_airfoil(decoded[i]); t = renorm_airfoil(target[i])
        if g is not None and t is not None and g.shape == t.shape:
            xy_mse[i] = float(np.mean((g - t) ** 2))

    disp = (delta_pred.std(dim=0) / torch.clamp(delta_true.std(dim=0), min=1e-12)).cpu().numpy()

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].hist(mag_ratio, bins=40, color="steelblue"); ax[0, 0].axvline(1.0, color="k", ls="--")
    ax[0, 0].axvline(np.median(mag_ratio), color="tomato", label=f"median={np.median(mag_ratio):.2f}")
    ax[0, 0].set_title("B. magnitude ratio ||pred||/||true||"); ax[0, 0].legend(); ax[0, 0].set_xlabel("ratio")
    med_raw = float(np.median(cos)); med_norm = float(np.median(cos_norm))
    amp = (1.0 - med_raw) / max(1.0 - med_norm, 1e-6)
    ax[0, 1].hist(cos, bins=40, color="seagreen", alpha=0.7, label=f"cos_raw med={med_raw:.2f}")
    ax[0, 1].hist(cos_norm, bins=40, color="darkorange", alpha=0.6, label=f"cos_norm med={med_norm:.2f}")
    ax[0, 1].axvline(med_raw, color="seagreen", ls="--"); ax[0, 1].axvline(med_norm, color="darkorange", ls="--")
    ax[0, 1].set_title(f"B. direction cosine: raw vs norm (amp {amp:.0f}x)")
    ax[0, 1].legend(fontsize=7); ax[0, 1].set_xlabel("cosine")
    ax[1, 0].scatter(true_l2, xy_mse, s=6, alpha=0.4); ax[1, 0].set_xlabel("true step ||delta|| (latent)")
    ax[1, 0].set_ylabel("decoded xy_mse"); ax[1, 0].set_title("E. error vs step magnitude"); ax[1, 0].grid(alpha=0.3)
    ax[1, 1].hist(disp.reshape(-1), bins=40, color="purple"); ax[1, 1].axvline(1.0, color="k", ls="--")
    ax[1, 1].set_title("F. per-dim dispersion std(pred)/std(true)"); ax[1, 1].set_xlabel("ratio")
    plt.tight_layout(); plt.savefig(out_dir / "B_magnitude_direction.png", dpi=200); plt.close(fig)
    return {
        "magnitude_ratio_median": float(np.median(mag_ratio)),
        "magnitude_ratio_mean": float(np.mean(mag_ratio)),
        "direction_cosine_median": float(np.median(cos)),
        "direction_cosine_mean": float(np.mean(cos)),
        "direction_cosine_norm_median": med_norm,
        "direction_cosine_norm_mean": float(np.mean(cos_norm)),
        "raw_vs_norm_amplification": float(amp),
        "dispersion_median": float(np.nanmedian(disp)),
        "xy_mse_mean": float(np.nanmean(xy_mse)),
        "interpretation": ("magnitude_ratio<1 => under-shoots step size (regression to mean); "
                           "cos_raw~1 => raw-space direction ok; dispersion<1 => under-dispersed. "
                           "DECISIVE: if cos_norm>=~0.95 while cos_raw~0.6 (amp>>1) => the gap is "
                           "AE latent dimension-scale heterogeneity (model_b Task#6 wall) -> loss "
                           "engineering won't help, only AE/parameterization change. If cos_norm~0.6 "
                           "too => genuine learnable direction gap -> direction-loss + progress worth it."),
        "n": int(n),
    }

@torch.no_grad()
def diag_magnitude_vs_trajectory(net, ddpm, ds, pairs, stats, cfg, device, out_dir,
                                 max_samples=1024, n_bins=20, seed=42):
    torch.manual_seed(seed)
    case = np.asarray(pairs.get("case_nums_np", np.zeros(len(ds), dtype=np.int64)))

    frac_all = np.zeros(len(ds), dtype=np.float32)
    for c in np.unique(case):
        idx = np.where(case == c)[0]
        if len(idx) > 1:
            frac_all[idx] = np.linspace(0.0, 1.0, len(idx))

    true_l2_all = np.linalg.norm(ds.delta.reshape(len(ds), -1), axis=1)

    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    n = min(max_samples, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(int)
    b = _batch(ds, idxs, device)
    zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    dp = ddpm.ddim_sample(
        net,
        (n, zc, npnts),
        b["grad"],
        b["z_current"],
        b["c"],
        b["alpha"],
        num_steps=5,
        z_initial=b["z_initial"],
        z_from_initial=b["z_from_initial"],
    )
    pred_l2 = (dp * d_std + d_mean).reshape(n, -1).norm(dim=1).cpu().numpy()
    frac_sub = frac_all[idxs]

    bins = np.linspace(0, 1, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2 * 100
    bi_all = np.clip(np.digitize(frac_all, bins) - 1, 0, n_bins - 1)
    bi_sub = np.clip(np.digitize(frac_sub, bins) - 1, 0, n_bins - 1)
    true_bin = np.array([np.nanmean(true_l2_all[bi_all == k]) if (bi_all == k).any() else np.nan for k in range(n_bins)])
    pred_bin = np.array([np.nanmean(pred_l2[bi_sub == k]) if (bi_sub == k).any() else np.nan for k in range(n_bins)])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(centers, true_bin, width=100 / n_bins * 0.9, color="steelblue", alpha=0.6, label="true |Δz| (all pairs)")
    ax.plot(centers, pred_bin, "o-", color="tomato", lw=2, markersize=4, label="predicted |Δz| (DDIM-5)")
    ax.set_xlabel("% location in trajectory (position in case)")
    ax.set_ylabel("step magnitude ||Δz|| (latent)")
    ax.set_title("E2. step magnitude vs trajectory position — true (bars) vs predicted (line)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_dir / "E2_magnitude_vs_trajectory.png", dpi=200); plt.close(fig)
    return {"trajectory_pct": [float(x) for x in centers],
            "true_mag": [float(x) for x in true_bin],
            "pred_mag": [float(x) for x in pred_bin]}

@torch.no_grad()
def diag_conditioning(net, ddpm, ds, stats, device, out_dir, max_samples=128, seed=42):
    torch.manual_seed(seed)
    n = min(max_samples, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(int)
    b = _batch(ds, idxs, device)
    zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    perm = torch.randperm(n, device=device)

    def gen(grad, z_current, c, alpha, z_initial=None, z_from_initial=None):
        if z_initial is None:
            z_initial = b["z_initial"]
        if z_from_initial is None:
            z_from_initial = b["z_from_initial"]
        return ddpm.sample(
            net,
            (n, zc, npnts),
            grad,
            z_current,
            c,
            alpha,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )

    base = gen(b["grad"], b["z_current"], b["c"], b["alpha"])
    base_norm = torch.clamp(base.reshape(n, -1).norm(dim=1), min=1e-12)
    variants = {
        "shuffle_c": gen(b["grad"], b["z_current"], b["c"][perm], b["alpha"]),
        "shuffle_grad": gen(b["grad"][perm], b["z_current"], b["c"], b["alpha"]),
        "zero_grad": gen(torch.zeros_like(b["grad"]), b["z_current"], b["c"], b["alpha"]),
        "shuffle_z_current": gen(
            b["grad"],
            b["z_current"][perm],
            b["c"],
            b["alpha"],
            z_initial=b["z_initial"][perm],
            z_from_initial=b["z_from_initial"][perm],
        ),
    }
    out = {}
    for k, v in variants.items():
        rel = ((v - base).reshape(n, -1).norm(dim=1) / base_norm).mean().item()
        out[k] = float(rel)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(out.keys()), list(out.values()), color="slateblue")
    ax.set_ylabel("relative output change ||Δ|| / ||base||")
    ax.set_title("C. conditioning sensitivity (higher = more used)")
    plt.xticks(rotation=20); plt.tight_layout()
    plt.savefig(out_dir / "C_conditioning_sensitivity.png", dpi=200); plt.close(fig)
    out["interpretation"] = ("~0 relative change => that input is ignored. z_current usually dominates; "
                             "if shuffle_c and shuffle_grad are both ~0 the model ignores the condition.")
    return out

@torch.no_grad()
def diag_diversity(net, ddpm, ds, stats, device, out_dir, n_cond=16, k_samples=8, seed=42, max_samples=None):
    torch.manual_seed(seed)
    if max_samples is not None:
        n_cond = min(n_cond, max_samples)
    n_cond = min(n_cond, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n_cond).astype(int)
    b = _batch(ds, idxs, device)
    zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]

    rep = lambda x: x.repeat_interleave(k_samples, dim=0)
    big = ddpm.sample(net, (n_cond * k_samples, zc, npnts),
                      rep(b["grad"]), rep(b["z_current"]), rep(b["c"]), rep(b["alpha"]),
                      z_initial=rep(b["z_initial"]), z_from_initial=rep(b["z_from_initial"]))
    big = big.reshape(n_cond, k_samples, -1)
    within_std = big.std(dim=1).mean(dim=1)
    delta_scale = big.mean(dim=1).norm(dim=1)
    rel = (within_std * np.sqrt(big.shape[-1]) / torch.clamp(delta_scale, min=1e-12)).cpu().numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rel, bins=20, color="darkorange")
    ax.set_xlabel("within-condition spread / step magnitude")
    ax.set_title(f"D. sample diversity ({k_samples} draws/condition)")
    plt.tight_layout(); plt.savefig(out_dir / "D_diversity.png", dpi=200); plt.close(fig)
    return {"rel_spread_median": float(np.median(rel)), "rel_spread_mean": float(np.mean(rel)),
            "interpretation": "near 0 => near-deterministic / collapsed; the true step is ~deterministic so small is expected."}

def diag_data_level(ds, ddpm, device, out_dir):
    delta = ds.delta.reshape(len(ds), -1).astype(np.float32)
    c = ds.c.astype(np.float32)
    delta_l2 = np.linalg.norm(delta, axis=1)

    X = np.concatenate([c, np.ones((len(c), 1), np.float32)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(X, delta, rcond=None)
    pred = X @ coef
    ss_res = np.sum((delta - pred) ** 2)
    ss_tot = np.sum((delta - delta.mean(0, keepdims=True)) ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    delta_norm = ds.delta_norm.reshape(len(ds), -1).astype(np.float32)
    sigma_T = float(np.sqrt(1.0 - float(ddpm.alpha_bars[-1])))
    snr = np.linalg.norm(delta_norm, axis=1) / (np.sqrt(delta_norm.shape[1]) * sigma_T)
    frac_low = float(np.mean(snr < 1.0))

    knn_mean = None
    try:
        from sklearn.neighbors import NearestNeighbors
        cz = (c - c.mean(0)) / (c.std(0) + 1e-8)
        K = 10
        nn = NearestNeighbors(n_neighbors=K + 1).fit(cz)
        _, nbr = nn.kneighbors(cz)
        dn = delta / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-12)
        coh = np.array([float(np.mean(dn[i] @ dn[nbr[i, 1:]].T)) for i in range(len(ds))], np.float32)
        knn_mean = float(coh.mean())
    except Exception:
        coh = None

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].hist(delta_l2, bins=60, color="steelblue"); ax[0].set_title("G. true delta ||L2|| distribution")
    ax[0].set_xlabel("||delta_z||")
    ax[1].hist(snr, bins=60, color="seagreen"); ax[1].axvline(1.0, color="tomato", ls="--")
    ax[1].set_title(f"G2. delta SNR vs noise floor ({frac_low:.0%} < 1)"); ax[1].set_xlabel("||delta||/noise_floor")
    if coh is not None:
        ax[2].hist(coh, bins=60, color="slateblue"); ax[2].set_title(f"G3. K-NN delta coherence (mean={knn_mean:.2f})")
        ax[2].set_xlabel("cosine among condition-neighbours")
    else:
        ax[2].text(0.5, 0.5, "K-NN: sklearn unavailable", ha="center", va="center")
        ax[2].axis("off")
    plt.tight_layout(); plt.savefig(out_dir / "G_data_level.png", dpi=200); plt.close(fig)
    return {
        "linear_R2_delta_from_conditions": r2,
        "delta_l2_mean": float(delta_l2.mean()),
        "delta_snr_mean": float(snr.mean()),
        "frac_delta_below_noise_floor": frac_low,
        "knn_delta_coherence_mean": knn_mean,
        "interpretation": ("low R^2 + low KNN coherence => conditions barely determine the step (ambiguous task); "
                           "high frac below noise floor => steps buried in diffusion noise."),
    }

def main():
    from .metrics import save_json
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--max_samples", type=int, default=256)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    out_dir = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[diag] checkpoint={args.checkpoint}  device={device}  out={out_dir}  test_pairs={len(test_ds)}")

    results = {}
    print("[diag] A per-timestep noise loss ...")
    results["A_per_timestep_loss"] = diag_per_timestep_loss(net, ddpm, test_ds, device, out_dir, max_samples=min(1024, args.max_samples * 4))
    print("[diag] B/E/F magnitude, direction, error-vs-stepsize, dispersion ...")
    results["B_magnitude_direction"] = diag_magnitude_direction(net, ddpm, ae, test_ds, test_pairs, stats, cfg, device, out_dir, max_samples=args.max_samples)
    print("[diag] E2 magnitude vs trajectory position ...")
    results["E2_magnitude_vs_trajectory"] = diag_magnitude_vs_trajectory(net, ddpm, test_ds, test_pairs, stats, cfg, device, out_dir, max_samples=min(2048, args.max_samples * 4))
    print("[diag] C conditioning sensitivity ...")
    results["C_conditioning"] = diag_conditioning(net, ddpm, test_ds, stats, device, out_dir, max_samples=min(128, args.max_samples))
    print("[diag] D diversity ...")
    results["D_diversity"] = diag_diversity(net, ddpm, test_ds, stats, device, out_dir, max_samples=args.max_samples)
    print("[diag] G data-level (well-posedness) ...")
    results["G_data_level"] = diag_data_level(test_ds, ddpm, device, out_dir)

    save_json(results, out_dir / "diag_analyse.json")
    print(f"[diag] saved -> {out_dir}")

    b = results["B_magnitude_direction"]
    print(f"\n=== SHORT VERDICT ===")
    print(f"  magnitude ratio (median): {b['magnitude_ratio_median']:.3f}  (<1 = under-shoots step size)")
    print(f"  cos_raw  (median): {b['direction_cosine_median']:.3f}  (raw latent direction; 1 = perfect)")
    print(f"  cos_norm (median): {b['direction_cosine_norm_median']:.3f}  (normalized-space direction)")
    print(f"  raw/norm amplification: {b['raw_vs_norm_amplification']:.1f}x  "
          f"(>>1 + high cos_norm => AE dimension-scale wall: direction-loss/progress won't help)")
    print(f"  per-dim dispersion: {b['dispersion_median']:.3f}  (<1 = under-dispersed / mean-reverting)")
    g = results["G_data_level"]
    print(f"  task: linear R2(delta|cond)={g['linear_R2_delta_from_conditions']:.3f}  "
          f"KNN coherence={g['knn_delta_coherence_mean']}  frac<noise={g['frac_delta_below_noise_floor']:.0%}")

def _decode(ae, z, cfg):
    try:
        ae.change_auto_batch(True)
    except Exception:
        pass
    return ae.decode_z(z, z_ae_mode=cfg.z_ae_mode, normalized_data=cfg.normalize_z,
                       denormalize_output=True)[0].detach().cpu().numpy().astype(np.float32)

if __name__ == "__main__":
    main()
