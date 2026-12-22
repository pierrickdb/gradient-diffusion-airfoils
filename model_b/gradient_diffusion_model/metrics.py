from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

try:
    import scienceplots
    plt.style.use("science")
except Exception:
    pass

def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def _default(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)

def _load_json_if_exists(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)

def _insert_after_key(mapping, after_key, new_items):
    out = {}
    inserted = False
    for key, value in mapping.items():
        out[key] = value
        if key == after_key:
            out.update(new_items)
            inserted = True
    if not inserted:
        out.update(new_items)
    return out

def attach_rollout_metrics(metrics_summary, run_dir, clip=0.075):
    run_dir = Path(run_dir)
    clip_str = str(float(clip))
    candidates = [
        run_dir / "diag_pipeline" / "rollout" / f"rollout_eval_clip{clip_str}.json",
        run_dir / "plots" / f"rollout_eval_clip{clip_str}.json",
    ]
    rollout = None
    rollout_path = None
    for path in candidates:
        rollout = _load_json_if_exists(path)
        if rollout is not None:
            rollout_path = path
            break
    if rollout is None:
        return metrics_summary

    ddm = metrics_summary.get("DDM", {})
    gen = ddm.get("generation_metrics", {})
    if not isinstance(gen, dict):
        return metrics_summary

    additions = {
        f"rollout_clip_{str(clip).replace('.', '_')}_xy_mse": rollout.get("rollout_final_xy_mse_mean"),
        f"rollout_clip_{str(clip).replace('.', '_')}_xy_mse_median": rollout.get("rollout_final_xy_mse_median"),
        f"rollout_clip_{str(clip).replace('.', '_')}_n_cases": rollout.get("n_cases"),
        f"rollout_clip_{str(clip).replace('.', '_')}_source": str(rollout_path.relative_to(run_dir)),
    }
    ddm["generation_metrics"] = _insert_after_key(gen, "xy_mse", additions)
    metrics_summary["DDM"] = ddm
    return metrics_summary

def save_loss_csv(path, epochs, values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"epoch": list(epochs), "loss": list(values)}).to_csv(path, index=False)

def train_test_loss_plot(train_csv, test_csv, out_png, title="Train vs Test Loss"):
    tr = pd.read_csv(train_csv); te = pd.read_csv(test_csv)
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6,4))
    plt.plot(tr["epoch"], tr["loss"], label="train")
    plt.plot(te["epoch"], te["loss"], label="test")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(out_png, dpi=250); plt.close()

def train_loss_plot(train_csv, out_png, title="Train Loss", y_max=None):
    tr = pd.read_csv(train_csv)
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6,4))
    plt.plot(tr["epoch"], tr["loss"])
    if y_max is not None: plt.ylim(top=y_max)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title(title); plt.tight_layout()
    plt.savefig(out_png, dpi=250); plt.close()

def smooth_train_test_loss_plot(train_csv, test_csv, out_png, title="Smoothed Train vs Test Loss", y_max=None, window=20):
    tr = pd.read_csv(train_csv); te = pd.read_csv(test_csv)
    tr_s = tr["loss"].rolling(window=max(1, int(window)), min_periods=1).mean()
    te_s = te["loss"].rolling(window=max(1, int(window)), min_periods=1).mean()
    out_png = Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6,4))
    plt.plot(tr["epoch"], tr_s, label="train smooth")
    plt.plot(te["epoch"], te_s, label="test smooth")
    if y_max is not None: plt.ylim(top=y_max)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(out_png, dpi=250); plt.close()

def plateau_summary(epochs, losses, smooth_window=20, future_window=20):
    vals = np.asarray(losses, dtype=np.float64)
    if vals.size == 0: return {"plateau_epoch": None, "best_loss": None}
    best_idx = int(np.nanargmin(vals))
    tail = vals[-min(len(vals), int(future_window)):]
    head = vals[:min(len(vals), int(future_window))]
    return {
        "best_epoch": int(list(epochs)[best_idx]),
        "best_loss": float(vals[best_idx]),
        "last_loss": float(vals[-1]),
        "early_mean": float(np.nanmean(head)),
        "tail_mean": float(np.nanmean(tail)),
        "tail_std": float(np.nanstd(tail)),
    }

def _normalize_xy(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2: return None
    if pts.shape[0] == 2: return pts
    if pts.shape[1] == 2: return pts.T
    return None

def renorm_airfoil(points_xy):
    pts = _normalize_xy(points_xy)
    if pts is None or pts.shape[1] < 4 or not np.all(np.isfinite(pts)): return None
    pts = pts.copy(); x = pts[0]; y = pts[1]
    x = x - np.min(x); chord = max(float(np.max(x)), 1e-8)
    pts[0] = x / chord; pts[1] = y / chord - 0.5 * (y[0] + y[-1]) / chord
    return pts.astype(np.float32)

def _close_loop(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] != 2 or pts.shape[1] < 4:
        return None
    if not np.all(np.isfinite(pts)):
        return None
    if np.linalg.norm(pts[:, 0] - pts[:, -1]) > 1e-6:
        pts = np.concatenate([pts, pts[:, :1]], axis=1)
    return pts

def _roll_start(points_xy, start_idx):
    pts = np.asarray(points_xy, dtype=np.float32)
    core = pts[:, :-1]
    rolled = np.roll(core, -int(start_idx), axis=1)
    return np.concatenate([rolled, rolled[:, :1]], axis=1)

def _resample_closed_loop(points_xy, n_points):
    pts = np.asarray(points_xy, dtype=np.float32)
    seg = np.diff(pts, axis=1)
    seg_len = np.sqrt((seg ** 2).sum(axis=0))
    total = float(seg_len.sum())
    if total <= 1e-8:
        return None
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    sample_s = np.linspace(0.0, total, int(n_points) + 1, dtype=np.float32)
    x = np.interp(sample_s, cum, pts[0]).astype(np.float32)
    y = np.interp(sample_s, cum, pts[1]).astype(np.float32)
    return np.vstack([x, y]).astype(np.float32)

def _select_te_start(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    core = pts[:, :-1]
    x = core[0]
    y = core[1]
    max_x = float(np.max(x))
    mask = x >= (max_x - 0.01 * max(1e-6, np.ptp(x)))
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return int(np.argmax(x))
    return int(idxs[np.argmin(np.abs(y[idxs]))])

def _choose_upper_first(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    core = pts[:, :-1]
    half = max(2, core.shape[1] // 2)
    return float(np.mean(core[1, :half])) >= float(np.mean(core[1, half:]))

def canonicalize_airfoil_loop(points_xy, n_points=399):
    pts = _close_loop(points_xy)
    if pts is None:
        return None
    start_idx = _select_te_start(pts)
    candidate_a = _roll_start(pts, start_idx)
    candidate_b = _roll_start(pts[:, ::-1], pts.shape[1] - 2 - start_idx)
    if _choose_upper_first(candidate_a):
        chosen = candidate_a
    elif _choose_upper_first(candidate_b):
        chosen = candidate_b
    else:
        chosen = candidate_a
    return _resample_closed_loop(chosen, n_points=n_points)

def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3, n_grid=200):
    pts = _normalize_xy(points_xy)
    if pts is None or pts.shape[1] < 20: return None
    x, y = pts[0], pts[1]
    idx = np.argsort(x); x = x[idx]; y = y[idx]
    xu=[]; yu=[]; yl=[]; i=0; n=len(x)
    while i<n:
        j=i+1
        while j<n and abs(x[j]-x[i])<tol: j+=1
        xu.append(float(np.mean(x[i:j]))); yu.append(float(np.max(y[i:j]))); yl.append(float(np.min(y[i:j]))); i=j
    xu=np.asarray(xu,np.float32); yu=np.asarray(yu,np.float32); yl=np.asarray(yl,np.float32)
    mask=(xu>=x_min)&(xu<=x_max); xu=xu[mask]; yu=yu[mask]; yl=yl[mask]
    if len(xu)<20: return None
    grid=np.linspace(float(xu.min()), float(xu.max()), n_grid, dtype=np.float32)
    return grid, np.interp(grid,xu,yu).astype(np.float32), np.interp(grid,xu,yl).astype(np.float32)

def shape_distance(points_a, points_b, n_grid=200):
    a = split_upper_lower(points_a, n_grid=n_grid); b = split_upper_lower(points_b, n_grid=n_grid)
    if a is None or b is None: return None
    xa,yua,yla=a; xb,yub,ylb=b
    xmin=max(float(xa.min()),float(xb.min())); xmax=min(float(xa.max()),float(xb.max()))
    if xmax<=xmin: return None
    grid=np.linspace(xmin,xmax,n_grid,dtype=np.float32)
    diff=np.stack([np.interp(grid,xa,yua)-np.interp(grid,xb,yub), np.interp(grid,xa,yla)-np.interp(grid,xb,ylb)],axis=0)
    return {"mse": float(np.mean(diff**2)), "mae": float(np.mean(np.abs(diff))), "numel": int(diff.size)}

def airfoil_statistics(points_xy):
    s = split_upper_lower(points_xy)
    if s is None: return None
    x,yu,yl=s; th=yu-yl; cam=0.5*(yu+yl)
    return {
        "max_thickness": float(np.max(th)), "mean_thickness": float(np.mean(th)),
        "x_max_thickness": float(x[np.argmax(th)]), "max_camber_abs": float(np.max(np.abs(cam))),
        "mean_camber": float(np.mean(cam)), "x_max_camber_abs": float(x[np.argmax(np.abs(cam))]),
    }

def mean_stat(dicts, key):
    vals=[d[key] for d in dicts if d is not None and key in d and np.isfinite(d[key])]
    return float(np.mean(vals)) if vals else float("nan")

@torch.no_grad()
#take test delta pass q_sample and predict delta 
def test_evaluation_delta(unet, sampler, test_loader, device="cpu"):
    unet.eval(); total=0.0; n=0
    for batch in test_loader:
        batch={k:v.to(device) for k,v in batch.items()}
        loss=sampler.loss(unet,batch)
        bs=batch["delta"].shape[0]
        total += float(loss.item())*bs; n += bs
    return {"test_delta_noise_loss": total/max(n,1), "n_test": int(n), "pred_mode": "epsilon_on_delta_z"}

@torch.no_grad()
def evaluate_generation_delta(unet, sampler, ae, ds, pairs, stats, cfg, device="cpu", max_samples=None, seed=42):
    if seed is not None: torch.manual_seed(int(seed))
    unet.eval(); ae.eval()
    n = len(ds) if max_samples is None else min(int(max_samples), len(ds))
    batch = {k: torch.stack([ds[i][k] for i in range(n)]).to(device)for k in ["grad", "z_current", "c", "alpha", "z_initial", "z_from_initial"]}
    z_channels, n_points = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    ddim_steps = getattr(cfg, "eval_ddim_steps", None)
    n_avg = max(1, int(getattr(cfg, "eval_n_avg", 1) or 1))

    #take batch of test deltas and generated delta by ddim5
    def _one():
        if ddim_steps:
            return sampler.ddim_sample(unet, (n, z_channels, n_points), batch["grad"], batch["z_current"],
                                       batch["c"], batch["alpha"], num_steps=int(ddim_steps),
                                       z_initial=batch["z_initial"], z_from_initial=batch["z_from_initial"])
        return sampler.sample(unet, (n, z_channels, n_points), batch["grad"], batch["z_current"],
                              batch["c"], batch["alpha"],
                              z_initial=batch["z_initial"], z_from_initial=batch["z_from_initial"])

    avg_mode = getattr(cfg, "eval_avg_mode", "mean")
    samples = torch.stack([_one() for _ in range(n_avg)], 0)
    delta_norm = samples.mean(0)
    if avg_mode == "magpreserve" and n_avg > 1:

        per_mag = samples.flatten(2).norm(dim=2).mean(0)
        mean_mag = delta_norm.flatten(1).norm(dim=1).clamp_min(1e-8)
        delta_norm = delta_norm * (per_mag / mean_mag).view(-1, *([1] * (delta_norm.ndim - 1)))
    d_mean = torch.as_tensor(stats["d_mean"], dtype=delta_norm.dtype, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=delta_norm.dtype, device=device)
    delta = delta_norm * d_std + d_mean
    z_pred = batch["z_current"] + delta
    z_true = torch.as_tensor(pairs["z_next"][:n], dtype=z_pred.dtype, device=device)
    latent_delta_mse = float(F.mse_loss(z_pred, z_true).item())
    try: ae.change_auto_batch(True)
    except Exception: pass
    decoded = ae.decode_z(z_pred, z_ae_mode=cfg.z_ae_mode, normalized_data=cfg.normalize_z, denormalize_output=True)[0].detach().cpu().numpy()
    try: ae.change_auto_batch(False)
    except Exception: pass
    target = pairs["next_airfoils_np"][:n]
    rows=[]; xy_mses=[]; xy_maes=[]; shape_mses=[]; shape_maes=[]; gen_stats=[]; true_stats=[]; success=0
    for i in range(n):
        gen = renorm_airfoil(decoded[i]); tru = renorm_airfoil(target[i])
        row={"sample_idx": i, "case_num": int(pairs["case_nums_np"][i]) if "case_nums_np" in pairs else i}
        if gen is not None and tru is not None:
            success += 1
            if gen.shape == tru.shape:
                diff=gen-tru; row["xy_mse"]=float(np.mean(diff**2)); row["xy_mae"]=float(np.mean(np.abs(diff)))
                xy_mses.append(row["xy_mse"]); xy_maes.append(row["xy_mae"])
            sd=shape_distance(gen, tru)
            if sd is not None:
                row["shape_mse"]=sd["mse"]; row["shape_mae"]=sd["mae"]; shape_mses.append(sd["mse"]); shape_maes.append(sd["mae"])
            gs=airfoil_statistics(gen); ts=airfoil_statistics(tru); gen_stats.append(gs); true_stats.append(ts)
        rows.append(row)
    stat_keys=["max_thickness","mean_thickness","x_max_thickness","max_camber_abs","mean_camber","x_max_camber_abs"]
    stat_summary={k:{"generated_mean": mean_stat(gen_stats,k), "true_mean": mean_stat(true_stats,k)} for k in stat_keys}

    flat_stats={}
    for k in stat_keys:
        flat_stats[f"{k}_generated"]=mean_stat(gen_stats,k); flat_stats[f"{k}_true"]=mean_stat(true_stats,k)
    df=pd.DataFrame(rows)

    xy=np.asarray(xy_mses, dtype=float)
    worst={}
    if "xy_mse" in df.columns and df["xy_mse"].notna().any():
        wi=int(df["xy_mse"].idxmax())
        worst={"xy_worst_sample_index": int(df.loc[wi,"sample_idx"]), "xy_worst_case_num": int(df.loc[wi,"case_num"])}
    _nan=float("nan")
    metrics={
        "metric_definition": "gradient delta-z DDPM (one-step generation; decode z_current + predicted delta)",
        "generated_samples": int(n),
        "dropped_invalid_samples": int(n - success),
        "latent_delta_mse": latent_delta_mse,
        "xy_mse": float(np.mean(xy)) if xy.size else _nan,
        "xy_mae": float(np.mean(xy_maes)) if xy_maes else _nan,
        "xy_rmse": float(np.sqrt(np.mean(xy))) if xy.size else _nan,
        "xy_mse_sample_mean": float(np.mean(xy)) if xy.size else _nan,
        "xy_mse_sample_median": float(np.median(xy)) if xy.size else _nan,
        "xy_mse_sample_p90": float(np.percentile(xy,90)) if xy.size else _nan,
        "xy_mse_sample_p95": float(np.percentile(xy,95)) if xy.size else _nan,
        "xy_mse_sample_max": float(np.max(xy)) if xy.size else _nan,
        "xy_mae_sample_mean": float(np.mean(xy_maes)) if xy_maes else _nan,
        "xy_mae_sample_median": float(np.median(xy_maes)) if xy_maes else _nan,
        **worst,
        "shape_mse": float(np.mean(shape_mses)) if shape_mses else _nan,
        "shape_mae": float(np.mean(shape_maes)) if shape_maes else _nan,
        "latent_mse": latent_delta_mse,

        "tip_error_l2": _nan, "tip_upper_1_error_l2": _nan, "tip_lower_1_error_l2": _nan,
        "aoa_mae": _nan, "aoa_rmse": _nan, "aoa_bias": _nan, "aoa_corr": _nan,
        "aoa_true_mean": _nan, "aoa_true_std": _nan, "aoa_pred_mean": _nan, "aoa_pred_std": _nan,
        "aoa_note": "no AoA head in the gradient model (alpha is conditioning only) -> AoA metrics are NaN",
        "contour_extraction_success_rate": float(success/max(n,1)),
        "airfoil_statistics_generated_vs_true": flat_stats,
        "n_generation": int(n),
    }
    return metrics, df

@torch.no_grad()
def ae_reconstruction_floor(ae, z_latents_np, airfoils_np, cfg, device, max_samples=512):
    z = np.asarray(z_latents_np, dtype=np.float32)
    a = np.asarray(airfoils_np, dtype=np.float32)
    n = min(len(z), len(a)); z = z[:n]; a = a[:n]
    if max_samples and n > max_samples:
        idx = np.linspace(0, n - 1, max_samples).astype(int); z = z[idx]; a = a[idx]
    zt = torch.as_tensor(z, dtype=torch.float32, device=device)
    try: ae.change_auto_batch(True)
    except Exception: pass
    decoded = ae.decode_z(zt, z_ae_mode=cfg.z_ae_mode, normalized_data=cfg.normalize_z,
                          denormalize_output=True)[0].detach().cpu().numpy()
    try: ae.change_auto_batch(False)
    except Exception: pass
    mses = []; maes = []
    for i in range(len(a)):
        g = renorm_airfoil(decoded[i]); t = renorm_airfoil(a[i])
        if g is not None and t is not None and g.shape == t.shape:
            d = g - t; mses.append(float(np.mean(d ** 2))); maes.append(float(np.mean(np.abs(d))))
    _nan = float("nan")
    return {
        "ae_floor_n": int(len(mses)),
        "ae_floor_xy_recon_mse": float(np.mean(mses)) if mses else _nan,
        "ae_floor_xy_recon_rmse": float(np.sqrt(np.mean(mses))) if mses else _nan,
        "ae_floor_xy_recon_mae": float(np.mean(maes)) if maes else _nan,
    }

def _case_endpoint_indices(pairs):
    case = np.asarray(pairs["case_nums_np"]); slc = np.asarray(pairs["slice_curr_np"])
    init_idx, final_idx = [], []
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]
        idx = idx[np.argsort(slc[idx])]
        init_idx.append(int(idx[0])); final_idx.append(int(idx[-1]))
    return np.asarray(init_idx), np.asarray(final_idx)

def safe_ae_floor(ae, test_pairs, cfg, device):
    try:
        init_i, final_i = _case_endpoint_indices(test_pairs)
        tgt = ae_reconstruction_floor(ae, test_pairs["z_next"][final_i],
                                      test_pairs["next_airfoils_np"][final_i], cfg, device, max_samples=None)
        ini = ae_reconstruction_floor(ae, test_pairs["z_current"][init_i],
                                      test_pairs["current_airfoils_np"][init_i], cfg, device, max_samples=None)
        traj = ae_reconstruction_floor(ae, test_pairs["z_next"], test_pairs["next_airfoils_np"], cfg, device)
        return {
            "description": ("AE encode->decode recon on the TEST-SPLIT case endpoints "
                            f"(n_target={tgt['ae_floor_n']} finals, n_init={ini['ae_floor_n']} inits) -- SAME "
                            "basis as model_a. Use ae_floor_target_xy_recon_rmse as the fair DDM lower bound."),
            "ae_floor_target_n": tgt["ae_floor_n"],
            "ae_floor_target_xy_recon_mse": tgt["ae_floor_xy_recon_mse"],
            "ae_floor_target_xy_recon_rmse": tgt["ae_floor_xy_recon_rmse"],
            "ae_floor_target_xy_recon_mae": tgt["ae_floor_xy_recon_mae"],
            "ae_floor_init_n": ini["ae_floor_n"],
            "ae_floor_init_xy_recon_mse": ini["ae_floor_xy_recon_mse"],
            "ae_floor_init_xy_recon_rmse": ini["ae_floor_xy_recon_rmse"],
            "note": ("Endpoint floor = model_a-comparable. The per-step trajectory targets (intermediate, "
                     "wavier shapes) have a HIGHER floor: ae_floor_trajectory_xy_recon_mse="
                     f"{traj['ae_floor_xy_recon_mse']:.3e} (n={traj['ae_floor_n']})."),
            "ae_floor_trajectory_xy_recon_mse": traj["ae_floor_xy_recon_mse"],
            "ae_floor_trajectory_xy_recon_rmse": traj["ae_floor_xy_recon_rmse"],
        }
    except Exception as e:
        return {"description": "AE_floor skipped", "error": f"{type(e).__name__}: {e}"}

def readabilify(obj, thresh=1e-3):
    if isinstance(obj, dict):
        return {k: readabilify(v, thresh) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [readabilify(v, thresh) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if v != v or v == 0.0:
            return v
        return f"{v:.6e}" if abs(v) < thresh else v
    if isinstance(obj, np.integer):
        return int(obj)
    return obj
