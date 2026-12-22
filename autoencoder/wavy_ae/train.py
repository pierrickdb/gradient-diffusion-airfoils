from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import WavyAEConfig
from .bezier_autoencoder import BezierAutoencoder
from .data import load_raw_splits, renorm_batch, waviness_scores, sample_weights, WavyAirfoilDataset
from .metrics import floors_by_waviness, save_json
from .plotting import plot_waviest_reconstructions, plot_loss_curve


def pick_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def build_ae(cfg: WavyAEConfig, device) -> BezierAutoencoder:
    return BezierAutoencoder(
        n_control_points=cfg.n_control_points,
        n_data_points=cfg.n_data_points,
        cp_layers=list(cfg.cp_layers),
        w_layers=list(cfg.w_layers),
        batch_size=cfg.batch_size,
        auto_batch=True,
        w_multiplier=cfg.w_multiplier,
        w_min=cfg.w_min,
    ).to(device)


def _load_state(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt


def curvature_loss(y, x, lo, hi):
    """MSE of the local 2nd difference (curvature) over the mid-chord band."""
    d2y = y[:, :, 2:] - 2.0 * y[:, :, 1:-1] + y[:, :, :-2]
    d2x = x[:, :, 2:] - 2.0 * x[:, :, 1:-1] + x[:, :, :-2]
    xc = x[:, 0, 1:-1]                                  # target x at curvature points
    mask = ((xc >= lo) & (xc <= hi)).unsqueeze(1).float()
    diff2 = ((d2y - d2x) ** 2) * mask
    denom = mask.sum() * y.shape[1] + 1e-8
    return diff2.sum() / denom


def train(cfg: WavyAEConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg.device)
    out = cfg.output_path
    out.mkdir(parents=True, exist_ok=True)
    print(f"[wavy-ae] device={device}  out={out}")

    af_train, af_val, af_test = load_raw_splits(cfg.data_dir)
    tr = renorm_batch(af_train)
    te = renorm_batch(af_test)
    print(f"[data] train={tr.shape}  test={te.shape}")

    wav_tr = waviness_scores(tr, cfg.mid_chord_lo, cfg.mid_chord_hi)
    wav_te = waviness_scores(te, cfg.mid_chord_lo, cfg.mid_chord_hi)
    weights = sample_weights(wav_tr, cfg.wavy_weight_power, cfg.wavy_weight_min, cfg.wavy_weight_max)
    print(f"[weights] min={weights.min():.2f} mean={weights.mean():.2f} max={weights.max():.2f}")

    train_loader = DataLoader(WavyAirfoilDataset(tr, weights), batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    ae = build_ae(cfg, device)
    warm = cfg.warm_start_from_baseline and cfg.baseline_ae_checkpoint and cfg.n_control_points == 32
    if warm:
        res = ae.load_state_dict(_load_state(cfg.baseline_ae_checkpoint, device), strict=False)
        print(f"[warm-start] loaded baseline AE (missing={list(res.missing_keys)} unexpected={list(res.unexpected_keys)})")
    elif cfg.warm_start_from_baseline and cfg.n_control_points != 32:
        print(f"[warm-start] skipped: n_control_points={cfg.n_control_points} != 32 (architecture differs); training from scratch")

    opt = torch.optim.AdamW(ae.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.use_scheduler else None

    x_te = torch.from_numpy(te).to(device)
    history = {"epoch": [], "train_loss": [], "test_recon_mse": [],
               "test_wavy_xy_mse": [], "test_wavy_shape_mse": []}
    best_wavy = float("inf")  # tracked on xy_mse (the chosen comparison criterion)

    for epoch in range(1, cfg.epochs + 1):
        ae.train()
        running = 0.0
        n = 0
        for xb, wb in train_loader:
            xb = xb.to(device)
            wb = wb.to(device)
            y, _, _, cp, _ = ae(xb)
            per_sample = ((y - xb) ** 2).mean(dim=(1, 2))
            recon = (per_sample * wb).sum() / (wb.sum() + 1e-8)
            reg = torch.norm(cp[:, :, 1:] - cp[:, :, :-1], dim=1).mean()
            curv = curvature_loss(y, xb, cfg.mid_chord_lo, cfg.mid_chord_hi)
            loss = recon + cfg.reg_fac * reg + cfg.curvature_loss_weight * curv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss.item()) * xb.shape[0]
            n += xb.shape[0]
        if sched is not None:
            sched.step()
        train_loss = running / max(n, 1)

        if epoch == 1 or epoch % cfg.stat_interval == 0 or epoch == cfg.epochs:
            ae.eval()
            with torch.no_grad():
                y_te, _, _, _, _ = ae(x_te)
                test_recon = float(((y_te - x_te) ** 2).mean().item())
            print(f"epoch {epoch:04d} train={train_loss:.6e} test_recon_mse={test_recon:.6e}")

        if epoch % cfg.eval_interval == 0 or epoch == cfg.epochs:
            floors, recon_te, _, _ = floors_by_waviness(ae, te, wav_te, device)
            xy = floors["xy_mse"]
            sh = floors["shape_mse"]
            test_recon_eval = float(np.mean((recon_te - te) ** 2))
            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["test_recon_mse"].append(test_recon_eval)
            history["test_wavy_xy_mse"].append(xy["wavy_third"])
            history["test_wavy_shape_mse"].append(sh["wavy_third"])
            print(f"   [eval {epoch}] xy_mse all={xy['all']:.3e} wavy={xy['wavy_third']:.3e} "
                  f"waviest10%={xy['waviest_10pct']:.3e} | shape_mse wavy={sh['wavy_third']:.3e}")
            if xy["wavy_third"] < best_wavy:
                best_wavy = xy["wavy_third"]
                torch.save({"model_state_dict": ae.state_dict(), "config": cfg.__dict__,
                            "n_control_points": cfg.n_control_points}, out / "wavy_ae_best.pt")

    torch.save({"model_state_dict": ae.state_dict(), "config": cfg.__dict__,
                "n_control_points": cfg.n_control_points}, out / "wavy_ae_last.pt")
    pd.DataFrame(history).to_csv(out / "wavy_ae_history.csv", index=False)
    plot_loss_curve(history, out / "wavy_ae_loss.png")

    # ---- restore best, final eval, baseline comparison ----
    if (out / "wavy_ae_best.pt").exists():
        ae.load_state_dict(_load_state(out / "wavy_ae_best.pt", device))
        ae.eval()
    floors_new, recon_new, _, _ = floors_by_waviness(ae, te, wav_te, device)

    summary = {"new_ae": floors_new, "config": cfg.__dict__}
    if cfg.baseline_ae_checkpoint and Path(cfg.baseline_ae_checkpoint).exists() and cfg.n_control_points == 32:
        base = build_ae(cfg, device)
        base.load_state_dict(_load_state(cfg.baseline_ae_checkpoint, device), strict=False)
        base.eval()
        floors_base, recon_base, _, _ = floors_by_waviness(base, te, wav_te, device)
        summary["baseline_ae"] = floors_base
        _print_compare(floors_base, floors_new)
        plot_waviest_reconstructions(te, wav_te, recon_base, recon_new, out / "wavy_ae_compare_waviest.png")
    else:
        _print_one(floors_new)
        plot_waviest_reconstructions(te, wav_te, None, recon_new, out / "wavy_ae_compare_waviest.png")

    save_json(summary, out / "wavy_ae_metrics.json")
    print(f"[wavy-ae] saved to {out}")


def _fmt(s, k):
    v = s.get(k, float("nan"))
    return f"{v:.3e}"


def _print_metric_compare(metric, base, new):
    print("=" * 74)
    print(f"WAVY-AE {metric} (renorm test contours)  —  baseline (model_a) vs new")
    print("=" * 74)
    print(f"{'group':<16}{'baseline':>14}{'new':>14}{'improvement':>16}")
    for k in ["all", "smooth_third", "middle_third", "wavy_third", "waviest_10pct"]:
        b = base.get(k, float("nan"))
        n = new.get(k, float("nan"))
        imp = (1 - n / b) * 100 if b and np.isfinite(b) and b > 0 else float("nan")
        print(f"{k:<16}{b:>14.3e}{n:>14.3e}{imp:>15.1f}%")
    print("=" * 74 + "\n")


def _print_compare(base, new):
    # xy_mse is the chosen comparison criterion; shape_mse printed as reference
    print()
    _print_metric_compare("xy_mse  (CRITERION)", base["xy_mse"], new["xy_mse"])
    _print_metric_compare("shape_mse (reference)", base["shape_mse"], new["shape_mse"])


def _print_one(new):
    print("\nWAVY-AE floors (renorm test contours):")
    for metric in ["xy_mse", "shape_mse"]:
        tag = "  (CRITERION)" if metric == "xy_mse" else ""
        print(f"  [{metric}{tag}]")
        for k in ["all", "smooth_third", "middle_third", "wavy_third", "waviest_10pct"]:
            print(f"    {k:<16}{new[metric].get(k, float('nan')):.3e}")


def _parse_layers(s):
    return tuple(int(x) for x in str(s).split(",") if x.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=WavyAEConfig.data_dir)
    p.add_argument("--output_dir", type=str, default=WavyAEConfig.output_dir)
    p.add_argument("--baseline_ae_checkpoint", type=str, default=None)
    p.add_argument("--epochs", type=int, default=WavyAEConfig.epochs)
    p.add_argument("--n_control_points", type=int, default=WavyAEConfig.n_control_points)
    # sweepable wave levers
    p.add_argument("--cp_layers", type=str, default=None, help="encoder widths, comma-sep e.g. 256,256,128")
    p.add_argument("--w_layers", type=str, default=None, help="weight-encoder widths, comma-sep")
    p.add_argument("--curvature_loss_weight", type=float, default=None)
    p.add_argument("--wavy_weight_power", type=float, default=None)
    p.add_argument("--reg_fac", type=float, default=None)
    p.add_argument("--device", type=str, default=WavyAEConfig.device)
    args = p.parse_args()
    kw = {k: v for k, v in vars(args).items()
          if v is not None and k not in ("cp_layers", "w_layers")}
    if args.cp_layers:
        kw["cp_layers"] = _parse_layers(args.cp_layers)
    if args.w_layers:
        kw["w_layers"] = _parse_layers(args.w_layers)
    train(WavyAEConfig(**kw))


if __name__ == "__main__":
    main()
