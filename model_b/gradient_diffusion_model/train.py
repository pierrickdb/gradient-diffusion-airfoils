from __future__ import annotations
from pathlib import Path
import argparse
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd

from .config import Config
from .utils import set_seed, pick_device
from .bezier_autoencoder import BezierAutoencoder
from .dataset import load_raw_splits, build_trajectory_pairs, encode_airfoils, GradientTrajectoryDataset, waviness_scores
from .unet import SimpleGradientUNet1D
from .diffusion import DDPM
from .metrics import (
    save_json, save_loss_csv, train_test_loss_plot, train_loss_plot,
    smooth_train_test_loss_plot, plateau_summary, test_evaluation_delta,
    evaluate_generation_delta, safe_ae_floor, readabilify, attach_rollout_metrics,
)
from .plotting import (
    plot_ae_reconstructions, plot_true_vs_generated, plot_chain_comparison,
    plot_chainplot_inference,
)

#bwd2:(3*z_i - 4*z_{i-1} + z_{i-2}) / 2 with early-step fallbacks.
def add_gradient_condition(pairs, ae, cfg: Config, device):
    mode = getattr(cfg, "gradient_mode", "prev_delta")
    z_current = pairs["z_current"]
    z_prev = encode_airfoils(ae, pairs["prev_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    if mode == "prev_delta":
        grad_z = z_current - z_prev
    elif mode == "bwd2":
        z_prev2 = encode_airfoils(ae, pairs["prev2_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
        prev_same = pairs["idx_prev_np"] == pairs["idx_current_np"]
        prev2_same = pairs["idx_prev2_np"] == pairs["idx_prev_np"]
        grad_z = ((3.0 * z_current - 4.0 * z_prev + z_prev2) / 2.0).astype(np.float32)
        grad_z[prev_same] = 0.0
        grad_z[~prev_same & prev2_same] = (z_current - z_prev)[~prev_same & prev2_same]
    else:
        raise ValueError(f"Unknown gradient_mode={mode!r}; expected 'prev_delta' or 'bwd2'.")
    pairs["grad_z"] = grad_z.astype(np.float32)
    return pairs

#take the checkpoint from cp128
def load_ae(cfg: Config, device):
    import hashlib

    n_cp = cfg.n_control_points
    cp_layers = list(cfg.cp_layers)
    w_layers = list(cfg.w_layers)
    w_multiplier = cfg.w_multiplier
    w_min = cfg.w_min
    state = None
    if cfg.ae_checkpoint:
        ckpt_path = Path(cfg.ae_checkpoint)
        print(f"[AE] loading checkpoint : {ckpt_path}")
        print(f"[AE] checkpoint exists  : {ckpt_path.exists()}")
        if ckpt_path.exists():
            md5 = hashlib.md5(ckpt_path.read_bytes()).hexdigest()
            print(f"[AE] checkpoint md5={md5} size={ckpt_path.stat().st_size} bytes")
        ckpt = torch.load(cfg.ae_checkpoint, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
            ac = ckpt.get("config", {}) or {}
            n_cp = ac.get("n_control_points", n_cp)
            if ac.get("cp_layers"):
                cp_layers = list(ac["cp_layers"])
            if ac.get("w_layers"):
                w_layers = list(ac["w_layers"])
            if ac.get("w_multiplier") is not None:
                w_multiplier = ac["w_multiplier"]
            if ac.get("w_min") is not None:
                w_min = ac["w_min"]
        else:
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        print(f"[AE] architecture: n_control_points={n_cp} cp_layers={cp_layers} w_layers={w_layers}")

    ae = BezierAutoencoder(
        n_control_points=int(n_cp),
        n_data_points=cfg.n_data_points,
        cp_layers=cp_layers,
        w_layers=w_layers,
        w_multiplier=w_multiplier,
        w_min=w_min,
        batch_size=cfg.batch_size,
        auto_batch=True,
    ).to(device)

    if state is not None:
        result = ae.load_state_dict(state, strict=False)
        missing = list(getattr(result, "missing_keys", []))
        unexpected = list(getattr(result, "unexpected_keys", []))
        print(f"[AE] loaded weights: missing_keys={missing} unexpected_keys={unexpected}")
        if not missing and not unexpected:
            print("[AE] checkpoint fully matched the Bezier AE architecture.")
    else:
        print("[AE] WARNING: cfg.ae_checkpoint is not set -> using a RANDOMLY INITIALIZED AE.")
    return ae

def prepare_split(df, airfoils, ae, cfg, device):
    pairs = build_trajectory_pairs(df, airfoils, step=cfg.step)
    pairs["z_current"] = encode_airfoils(ae, pairs["current_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["z_next"] = encode_airfoils(ae, pairs["next_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["z_initial"] = encode_airfoils(ae, pairs["initial_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    return add_gradient_condition(pairs, ae, cfg, device)

def subset_train_cases(df_train, airfoils_train, n_train_cases=None, data_fraction=100.0):
    """Data-ablation (thesis O3): keep only the first N TRAINING cases = optimization RUNS, ordered
    by case_num. n_train_cases (absolute) takes precedence over data_fraction (%). This MATCHES
    model_a's subset_fraction (one sample per case, arr[:n_keep] after sorting by case_num), so both
    models train on the SAME runs; the stepwise model just amplifies them into more trajectory
    pairs. Val/test always stay full. Applied to the raw split BEFORE pairs are built."""
    cases = np.sort(df_train["case_num"].unique())
    n_total = len(cases)
    if n_train_cases is not None:
        n_keep = max(1, min(int(n_train_cases), n_total))
    elif data_fraction is not None and float(data_fraction) < 100.0:
        n_keep = max(1, int(round(n_total * (float(data_fraction) / 100.0))))
    else:
        return df_train, airfoils_train
    keep = set(cases[:n_keep].tolist())
    mask = df_train["case_num"].isin(keep).to_numpy()
    df_sub = df_train[mask].reset_index(drop=True)
    af_sub = np.asarray(airfoils_train)[mask]
    print(f"[data_ablation] {n_keep}/{n_total} training cases (runs) -> {int(mask.sum())} pairs "
          f"(amplification {mask.sum() / max(1, n_keep):.1f} pairs/run)")
    return df_sub, af_sub

def filter_pairs_by_target_waviness(pairs: dict, mode: str = "all") -> dict:
    """Keep only smooth/middle/wavy target-waviness third in the training pairs."""
    mode = str(mode or "all").strip().lower()
    if mode in {"all", "none", ""}:
        return pairs
    aliases = {"mid": "middle", "medium": "middle"}
    mode = aliases.get(mode, mode)
    if mode not in {"smooth", "middle", "wavy"}:
        raise ValueError("train_waviness_filter must be one of: all, smooth, middle, wavy")
    if "next_airfoils_np" not in pairs:
        raise KeyError("next_airfoils_np is required for train_waviness_filter")

    wav = waviness_scores(pairs["next_airfoils_np"]).reshape(-1)
    order = np.argsort(wav)
    thirds = {
        "smooth": np.array_split(order, 3)[0],
        "middle": np.array_split(order, 3)[1],
        "wavy": np.array_split(order, 3)[2],
    }
    keep_idx = np.sort(thirds[mode].astype(np.int64))
    if keep_idx.size == 0:
        raise RuntimeError(f"train_waviness_filter={mode!r} produced zero pairs")

    n_before = len(wav)
    out = {}
    for key, value in pairs.items():
        arr = np.asarray(value)
        if len(arr) == n_before:
            out[key] = arr[keep_idx]
        else:
            out[key] = value
    print(
        f"[data_ablation] train_waviness_filter={mode}: keep {len(keep_idx)}/{n_before} "
        f"training pairs | waviness mean={float(np.mean(wav[keep_idx])):.4e} "
        f"range=[{float(np.min(wav[keep_idx])):.4e}, {float(np.max(wav[keep_idx])):.4e}]"
    )
    return out

def train(cfg: Config):
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    out = cfg.output_path
    out.mkdir(parents=True, exist_ok=True)

    #AE initialization
    ae = load_ae(cfg, device)

    #train/val/test splits
    (df_train, af_train), (df_val, af_val), (df_test, af_test) = load_raw_splits(cfg.data_dir)
    df_train, af_train = subset_train_cases(df_train, af_train, cfg.n_train_cases, cfg.data_fraction)
    train_pairs = prepare_split(df_train, af_train, ae, cfg, device)
    train_pairs = filter_pairs_by_target_waviness(train_pairs, getattr(cfg, "train_waviness_filter", "all"))
    val_pairs = prepare_split(df_val, af_val, ae, cfg, device)
    test_pairs = prepare_split(df_test, af_test, ae, cfg, device)

    #data loaders
    train_ds = GradientTrajectoryDataset(train_pairs, use_progress_condition=cfg.use_progress_condition) #(num_pairs, 3, 128)
    val_ds = GradientTrajectoryDataset(val_pairs, stats=train_ds.stats, use_progress_condition=cfg.use_progress_condition) 
    test_ds = GradientTrajectoryDataset(test_pairs, stats=train_ds.stats, use_progress_condition=cfg.use_progress_condition)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    #unet
    cfg.cond_dim = int(train_ds.c.shape[1])
    z_channels, n_points = train_ds.delta_norm.shape[1], train_ds.delta_norm.shape[2] #3 and 128
    net = SimpleGradientUNet1D(
        z_channels,
        n_points,
        cfg.cond_dim,
        cfg.alpha_dim,
        cfg.base_channels,
        cfg.time_dim,
        self_condition=cfg.self_condition,
        use_z_initial_condition=cfg.use_z_initial_condition,
        use_z_from_initial_condition=cfg.use_z_from_initial_condition,
    ).to(device)

    #ddpm
    ddpm = DDPM(cfg.timesteps, cfg.beta_start, cfg.beta_end, device=device,
                phase_weights=cfg.isw_phase_weights,
                prediction_type=cfg.prediction_type,
                delta_mean=train_ds.stats["d_mean"], delta_std=train_ds.stats["d_std"],
                grad_mean=train_ds.stats["g_mean"], grad_std=train_ds.stats["g_std"],
                direction_loss_weight=cfg.direction_loss_weight,
                direction_loss_progress_max=cfg.direction_loss_progress_max,
                direction_loss_delta_waviness_positive_only=cfg.direction_loss_delta_waviness_positive_only,
                direction_vector_loss_weight=cfg.direction_vector_loss_weight,
                direction_vector_loss_progress_max=cfg.direction_vector_loss_progress_max,
                self_condition=cfg.self_condition,
                self_condition_prob=cfg.self_condition_prob,
                log_mag_loss_weight=cfg.log_mag_loss_weight,
                waviness_weight_power=cfg.waviness_weight_power,
                waviness_median=(float(np.median(train_ds.target_waviness))
                                 if cfg.waviness_weight_power > 0 else None),
                waviness_clip=cfg.waviness_weight_clip,
                delta_l2_weight_power=cfg.delta_l2_weight_power,
                delta_l2_median=(float(np.median(np.linalg.norm(
                    train_ds.delta.reshape(len(train_ds), -1), axis=1)))
                    if cfg.delta_l2_weight_power > 0 else None),
                delta_l2_weight_progress_max=cfg.delta_l2_weight_progress_max,
                delta_l2_weight_clip=cfg.delta_l2_weight_clip,
                state_aug_prob=cfg.state_aug_prob,
                state_aug_std=cfg.state_aug_std,
                state_aug_progress_max=cfg.state_aug_progress_max)
    
    #optimizer
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)

    print("=" * 70)
    print(f"[arm] prediction_type = {cfg.prediction_type}"
          f"{'  (baseline)' if cfg.prediction_type == 'epsilon' else '  (x0 lever)'}")
    if ddpm.phase_weights is not None:
        n_bins = len(cfg.isw_phase_weights)
        pr = train_ds.progress.reshape(-1)
        binned = np.clip((pr * n_bins).astype(int), 0, n_bins - 1)
        share = [float((binned == k).mean()) for k in range(n_bins)]
        print(f"[arm] ISW phase weighting ON: weights={tuple(cfg.isw_phase_weights)} over {n_bins} bins "
              f"| pair share/bin={['%.2f' % s for s in share]} "
              f"(bin 0 = first {100.0 / n_bins:.0f}% weighted {cfg.isw_phase_weights[0]:.1f}x)")
    else:
        print("[arm] ISW phase weighting OFF (neutral loss)")
    print(f"[arm] direction_loss_weight = {cfg.direction_loss_weight}"
          f"{'  (1-cos in raw latent)' if cfg.direction_loss_weight > 0 else ''}")
    print(f"[arm] direction_vector_loss_weight = {cfg.direction_vector_loss_weight}"
          f"{'  (unit-vector MSE in raw latent)' if cfg.direction_vector_loss_weight > 0 else ''}")
    print(f"[arm] log_mag_loss_weight  = {cfg.log_mag_loss_weight}"
          f"{'  (log-magnitude in raw latent)' if cfg.log_mag_loss_weight > 0 else ''}")
    print(f"[arm] self_condition = {cfg.self_condition}  prob={cfg.self_condition_prob}")
    print(f"[arm] history conditioning = z_initial {cfg.use_z_initial_condition}, "
          f"z_current_minus_initial {cfg.use_z_from_initial_condition}")
    print(f"[arm] progress conditioning = {cfg.use_progress_condition}  -> cond_dim={cfg.cond_dim}"
          f"{'  (progress appended to c)' if cfg.use_progress_condition else ''}")
    print(f"[arm] stepcompression = {cfg.step}  gradient_mode = {cfg.gradient_mode}")
    print(f"[arm] train_waviness_filter = {getattr(cfg, 'train_waviness_filter', 'all')}")
    print(f"[arm] waviness reweighting power = {cfg.waviness_weight_power}"
          + (f"  (median={ddpm.waviness_median:.4f}, clip={tuple(cfg.waviness_weight_clip)}, "
             f"upweights wavy targets)" if cfg.waviness_weight_power > 0 else ""))
    print(f"[arm] delta L2 reweighting power = {cfg.delta_l2_weight_power}"
          + (f"  (median={ddpm.delta_l2_median:.4f}, clip={tuple(cfg.delta_l2_weight_clip)}, "
             f"progress_max={cfg.delta_l2_weight_progress_max})"
             if cfg.delta_l2_weight_power > 0 else ""))
    print(f"[arm] state augmentation = prob {cfg.state_aug_prob}, std {cfg.state_aug_std}, "
          f"progress_max {cfg.state_aug_progress_max}")
    print("=" * 70)

    with torch.no_grad():
        signal_share = float(ddpm.alpha_bars[-1] ** 0.5)
        d0 = torch.from_numpy(train_ds.delta_norm[: min(512, len(train_ds))]).to(device)
        tT = torch.full((d0.shape[0],), ddpm.timesteps - 1, device=device, dtype=torch.long)
        x_end, _ = ddpm.q_sample(d0, tT)
        print(f"[schedule] beta_end={cfg.beta_end} | forward t={ddpm.timesteps - 1}: "
              f"signal_share=sqrt(abar_T)={signal_share:.3f} (want ~0) | "
              f"x_end mean={x_end.mean().item():.3f} std={x_end.std().item():.3f} "
              f"(reverse start N(0,1): mean 0 / std 1)")
        if signal_share > 0.1:
            print(f"[schedule] WARNING: terminal SNR not ~0 ({signal_share:.0%} signal retained at t=T-1). "
                  f"Reverse starts from N(0,1) but forward ends elsewhere -> train/sample MISMATCH. "
                  f"Raise beta_end (or enforce zero terminal SNR).")

    best_val = float("inf")
    best_epoch = 0
    epochs_since_improve = 0
    stopped_early = False
    patience = int(cfg.early_stop_patience or 0)
    history = {"train_loss_epoch": [], "train_loss": [], "val_loss_epoch": [], "val_loss": []}

    # training loop
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        train_losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()} # take batch of 32 pairs
            loss = ddpm.loss(net, batch) # using q_sample to get x_t (by formula torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise )and noise, then passing through unet to get predicted delta, then calculating loss
            opt.zero_grad(set_to_none=True)
            loss.backward() #adjust the weights
            opt.step()
            train_losses.append(loss.item())

        #validation loop
        net.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                val_losses.append(ddpm.loss(net, batch).item())
        tr = float(np.mean(train_losses))
        va = float(np.mean(val_losses))
        print(f"epoch {epoch:04d} train={tr:.6e} val={va:.6e}")
        history["train_loss_epoch"].append(epoch); history["train_loss"].append(tr)
        history["val_loss_epoch"].append(epoch); history["val_loss"].append(va)

        ckpt = {"model_state_dict": net.state_dict(),"config": cfg.__dict__,"stats": train_ds.stats,"z_shape": (z_channels, n_points),}
        
        #early stopping check, to prevent overfitting
        torch.save(ckpt, out / "last.pt")
        if va < best_val - float(cfg.early_stop_min_delta):
            best_val = va
            best_epoch = epoch
            epochs_since_improve = 0
            torch.save(ckpt, out / "best.pt")
        else:
            epochs_since_improve += 1

        if patience > 0 and epochs_since_improve >= patience:
            stopped_early = True
            print(
                f"[early-stop] no val improvement > {cfg.early_stop_min_delta:g} for "
                f"{epochs_since_improve} epochs (patience={patience}); stopping at epoch {epoch}. "
                f"best_val={best_val:.6e} @ epoch {best_epoch}."
            )
            break

    if not stopped_early:
        print(f"[early-stop] not triggered; ran full {cfg.epochs} epochs. best_val={best_val:.6e} @ epoch {best_epoch}.")

    if cfg.restore_best_weights and (out / "best.pt").exists():
        best_ckpt = torch.load(out / "best.pt", map_location=device, weights_only=False)
        net.load_state_dict(best_ckpt["model_state_dict"])
        net.eval()
        print(f"[early-stop] restored best weights from epoch {best_epoch} (val={best_val:.6e}) for evaluation.")

    early_stop_info = {
        "enabled": bool(patience > 0),
        "patience": patience,
        "min_delta": float(cfg.early_stop_min_delta),
        "restore_best_weights": bool(cfg.restore_best_weights),
        "stopped_early": bool(stopped_early),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "epochs_run": int(history["val_loss_epoch"][-1]) if history["val_loss_epoch"] else 0,
        "max_epochs": int(cfg.epochs),
    }

    with open(out / "stats.pkl", "wb") as f:
        pickle.dump(train_ds.stats, f)

    csv_dir = out / "csv"
    metrics_dir = out / "metrics"
    csv_dir.mkdir(parents=True, exist_ok=True); metrics_dir.mkdir(parents=True, exist_ok=True)
    save_loss_csv(csv_dir / "train_loss_ddm.csv", history["train_loss_epoch"], history["train_loss"])
    save_loss_csv(csv_dir / "test_loss_ddm.csv", history["val_loss_epoch"], history["val_loss"])
    pd.DataFrame(history).to_csv(csv_dir / "training_history_gradient_ddpm.csv", index=False)
    train_test_loss_plot(csv_dir / "train_loss_ddm.csv", csv_dir / "test_loss_ddm.csv", metrics_dir / "train_test_loss_plot_ddm.png", title="Gradient-DDPM Train vs Val Loss")
    train_loss_plot(csv_dir / "train_loss_ddm.csv", metrics_dir / "train_loss_plot_ddm.png", title="Gradient-DDPM Train Loss", y_max=None)
    smooth_train_test_loss_plot(csv_dir / "train_loss_ddm.csv", csv_dir / "test_loss_ddm.csv", metrics_dir / "train_test_loss_plot_ddm_smooth.png", title="Gradient-DDPM Smoothed Train vs Val Loss", window=20)

    #test evaluation
    test_metrics = test_evaluation_delta(net, ddpm, test_loader, device=device) #test_delta_noise_loss, n_test ,prediction mode = x0
    gen_metrics, airfoil_stats_df = evaluate_generation_delta(
        unet=net, sampler=ddpm, ae=ae, ds=test_ds, pairs=test_pairs, stats=train_ds.stats, cfg=cfg,
        device=device, max_samples=cfg.max_generation_metric_samples, seed=cfg.seed,
    )
    airfoil_stats_df.to_csv(csv_dir / "gradient_ddpm_airfoil_statistics_per_sample.csv", index=False)
    if "xy_mse" in airfoil_stats_df.columns:
        airfoil_stats_df.sort_values("xy_mse", ascending=False).to_csv(csv_dir / "gradient_ddpm_xy_mse_outliers.csv", index=False)

    #head of AoA evaluation which is seperatly form DDPM (geometry)
    if getattr(cfg, "train_aoa_head", False):
        try:
            from .aoa import train_aoa_head as _train_aoa
            aoa_ckpt, aoa_m = _train_aoa(train_pairs, val_pairs, test_pairs, device, verbose=False)
            torch.save(aoa_ckpt, out / "aoa_head.pt")
            for k in ("aoa_mae", "aoa_rmse", "aoa_bias", "aoa_true_mean", "aoa_true_std",
                      "aoa_pred_mean", "aoa_pred_std", "aoa_corr", "aoa_n_cases",
                      "aoa_one_step_mae", "aoa_one_step_rmse", "aoa_one_step_bias",
                      "aoa_one_step_corr", "aoa_n_pairs", "aoa_basis"):
                gen_metrics[k] = aoa_m[k]
            gen_metrics["aoa_mode"] = aoa_m["mode"]
            gen_metrics["aoa_note"] = aoa_m["note"]
            print(f"[aoa] decoupled {aoa_m['mode']} delta head: one-step mae={aoa_m['aoa_one_step_mae']:.3f} "
                  f"-> rollout FINAL AoA over {aoa_m['aoa_n_cases']} cases mae={aoa_m['aoa_mae']:.3f} "
                  f"corr={aoa_m['aoa_corr']:.3f} -> aoa_head.pt + AoA metrics filled")
        except Exception as e:
            print(f"[aoa] head skipped ({type(e).__name__}: {e})")

    ae_floor = safe_ae_floor(ae, test_pairs, cfg, device)

    metrics_summary = {
        "AE_floor": ae_floor,
        "DDM": {
            "task": "stepwise delta_z prediction on trajectory pairs",
            "levers": {
                "prediction_type": cfg.prediction_type,
                "isw_phase_weights": list(cfg.isw_phase_weights) if cfg.isw_phase_weights else None,
                "direction_loss_weight": cfg.direction_loss_weight,
                "direction_loss_progress_max": cfg.direction_loss_progress_max,
                "direction_loss_delta_waviness_positive_only": cfg.direction_loss_delta_waviness_positive_only,
                "direction_vector_loss_weight": cfg.direction_vector_loss_weight,
                "direction_vector_loss_progress_max": cfg.direction_vector_loss_progress_max,
                "self_condition": cfg.self_condition,
                "self_condition_prob": cfg.self_condition_prob,
                "use_z_initial_condition": cfg.use_z_initial_condition,
                "use_z_from_initial_condition": cfg.use_z_from_initial_condition,
                "log_mag_loss_weight": cfg.log_mag_loss_weight,
                "use_progress_condition": cfg.use_progress_condition,
                "waviness_weight_power": cfg.waviness_weight_power,
                "delta_l2_weight_power": cfg.delta_l2_weight_power,
                "delta_l2_weight_progress_max": cfg.delta_l2_weight_progress_max,
                "state_aug_prob": cfg.state_aug_prob,
                "state_aug_std": cfg.state_aug_std,
                "state_aug_progress_max": cfg.state_aug_progress_max,
                "cond_dim": cfg.cond_dim,
                "gradient_mode": cfg.gradient_mode,
            },
            "pairing": {"stepcompression": int(cfg.step), "n_train_cases": (int(cfg.n_train_cases) if cfg.n_train_cases is not None else None), "data_fraction": float(cfg.data_fraction), "train_waviness_filter": getattr(cfg, "train_waviness_filter", "all"), "train_pairs": len(train_ds), "val_pairs": len(val_ds), "test_pairs": len(test_ds)},
            "gradient_condition": f"deployable latent proxy gradient_mode={cfg.gradient_mode}; replace with real SLSQP gradient when saved",
            "test_noise_metrics": test_metrics,
            "generation_metrics": gen_metrics,
            "early_stopping": early_stop_info,
            "plateau": plateau_summary(history["train_loss_epoch"], history["train_loss"], smooth_window=20, future_window=20),
            "history": {
                "train_loss_csv": "csv/train_loss_ddm.csv",
                "test_loss_csv": "csv/test_loss_ddm.csv",
                "training_history_csv": "csv/training_history_gradient_ddpm.csv",
                "airfoil_statistics_per_sample_csv": "csv/gradient_ddpm_airfoil_statistics_per_sample.csv",
            },
        }
    }
    #save metrics 
    metrics_summary = attach_rollout_metrics(metrics_summary, out, clip=0.075)
    save_json(metrics_summary, metrics_dir / "metrics_summary.json")
    save_json(readabilify(metrics_summary), metrics_dir / "metrics_summary_readable.json")
    save_json({
        "data_root": str(cfg.data_dir),
        "conditioning_columns": ["mach", "reynolds", "cl_target", "min_area"],
        "target": "delta_z = z_{i+k} - z_i",
        "stepcompression": int(cfg.step),
        "train_waviness_filter": getattr(cfg, "train_waviness_filter", "all"),
        "prediction_mode": f"{cfg.prediction_type} prediction for delta_z diffusion",
        "note": "No alpha prediction head is used; alpha is only a conditioning scalar.",
    }, out / "run_summary.json")

    #plotting
    bezier_plot_dir = out / "plots" / "bezier_test"
    bezier_plot_dir.mkdir(parents=True, exist_ok=True)
    print("[plots] rendering evaluation plots (AE recon, true_vs_reconstruction, chain) ...")
    plot_ae_reconstructions(ae, test_pairs["next_airfoils_np"], cfg, device,bezier_plot_dir / "bezier_ae_reconstructions_gradient_ddpm.png", seed=cfg.seed,)
    plot_true_vs_generated(
        ae, net, ddpm, test_ds, test_pairs, train_ds.stats, cfg, device,
        bezier_plot_dir / "true_vs_generated_bezier_airfoils_gradient_ddpm.png",
        selected_case_indices=[108, 67, 52, 119, 42],
        use_rollout_final=True,
        rollout_ddim_steps=5,
        rollout_delta_clip=0.075,
        seed=cfg.seed,
    )
    plot_chain_comparison(ae, net, ddpm, test_ds, test_pairs, train_ds.stats, cfg, device,bezier_plot_dir / "bezier_latent_chain_gradient_ddpm.png",idx=min(108, len(test_ds) - 1), seed=cfg.seed,)
    plot_chainplot_inference(ae, net, ddpm, test_ds, test_pairs, train_ds.stats, cfg, device,bezier_plot_dir / "chainplot_inference.png", n_steps=3, seed=cfg.seed,)
    print(f"[plots] saved to {bezier_plot_dir}")
    print(f"saved to {out}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=Config.data_dir)
    p.add_argument("--output_dir", type=str, default=Config.output_dir)
    p.add_argument("--ae_checkpoint", type=str, default=None)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--batch_size", type=int, default=Config.batch_size)
    p.add_argument("--step", type=int, default=Config.step)
    p.add_argument("--beta_end", type=float, default=Config.beta_end)
    p.add_argument("--eval_ddim_steps", type=int, default=Config.eval_ddim_steps)
    p.add_argument("--eval_n_avg", type=int, default=Config.eval_n_avg)
    p.add_argument("--device", type=str, default=Config.device)
    args = p.parse_args()
    cfg = Config(**vars(args))
    train(cfg)

if __name__ == "__main__":
    main()
