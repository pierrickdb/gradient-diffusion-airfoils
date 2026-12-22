from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch


# --------------------------------------------------------------------------- #
# geometry helpers (same definitions as the gradient_diffusion_model metrics)
# --------------------------------------------------------------------------- #
def _normalize_xy(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2:
        return None
    if pts.shape[0] == 2:
        return pts
    if pts.shape[1] == 2:
        return pts.T
    return None


def renorm_airfoil(points_xy):
    pts = _normalize_xy(points_xy)
    if pts is None or pts.shape[1] < 4 or not np.all(np.isfinite(pts)):
        return None
    pts = pts.copy()
    x = pts[0]
    y = pts[1]
    x = x - np.min(x)
    chord = max(float(np.max(x)), 1e-8)
    pts[0] = x / chord
    pts[1] = y / chord - 0.5 * (y[0] + y[-1]) / chord
    return pts.astype(np.float32)


def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3, n_grid=200):
    pts = _normalize_xy(points_xy)
    if pts is None or pts.shape[1] < 20:
        return None
    x, y = pts[0], pts[1]
    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]
    xu = []
    yu = []
    yl = []
    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1
        xu.append(float(np.mean(x[i:j])))
        yu.append(float(np.max(y[i:j])))
        yl.append(float(np.min(y[i:j])))
        i = j
    xu = np.asarray(xu, np.float32)
    yu = np.asarray(yu, np.float32)
    yl = np.asarray(yl, np.float32)
    mask = (xu >= x_min) & (xu <= x_max)
    xu = xu[mask]
    yu = yu[mask]
    yl = yl[mask]
    if len(xu) < 20:
        return None
    grid = np.linspace(float(xu.min()), float(xu.max()), n_grid, dtype=np.float32)
    return grid, np.interp(grid, xu, yu).astype(np.float32), np.interp(grid, xu, yl).astype(np.float32)


def shape_distance(points_a, points_b, n_grid=200):
    a = split_upper_lower(points_a, n_grid=n_grid)
    b = split_upper_lower(points_b, n_grid=n_grid)
    if a is None or b is None:
        return None
    xa, yua, yla = a
    xb, yub, ylb = b
    xmin = max(float(xa.min()), float(xb.min()))
    xmax = min(float(xa.max()), float(xb.max()))
    if xmax <= xmin:
        return None
    grid = np.linspace(xmin, xmax, n_grid, dtype=np.float32)
    diff = np.stack([
        np.interp(grid, xa, yua) - np.interp(grid, xb, yub),
        np.interp(grid, xa, yla) - np.interp(grid, xb, ylb),
    ], axis=0)
    return {"mse": float(np.mean(diff ** 2)), "mae": float(np.mean(np.abs(diff))), "numel": int(diff.size)}


# --------------------------------------------------------------------------- #
# AE roundtrip + waviness-stratified shape floor
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ae_roundtrip(ae, airfoils_np, device, batch_size=256):
    ae.eval()
    try:
        ae.change_auto_batch(True)
    except Exception:
        pass
    x = torch.tensor(np.asarray(airfoils_np, dtype=np.float32))
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].clone().to(device)
        y, _, _, _, _ = ae(xb)
        out.append(y.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def floors_by_waviness(ae, airfoils_renorm, waviness, device, batch_size=256):
    """Reconstruct airfoils_renorm with `ae`; return per-airfoil arrays plus a
    waviness-stratified summary for BOTH metrics:
      - xy_mse : per-point xy reconstruction MSE (the chosen comparison criterion)
      - shape_mse : upper/lower surface distance (parameterization-invariant)
    Returns (summary_dict, recon, shape_mse_arr, xy_mse_arr)."""
    recon = ae_roundtrip(ae, airfoils_renorm, device, batch_size=batch_size)
    n = len(airfoils_renorm)
    shape_mse = np.full(n, np.nan, dtype=np.float32)
    xy_mse = np.full(n, np.nan, dtype=np.float32)
    for i in range(n):
        sd = shape_distance(airfoils_renorm[i], recon[i])
        if sd is not None:
            shape_mse[i] = sd["mse"]
        r = renorm_airfoil(recon[i])
        t = airfoils_renorm[i]
        if r is not None and r.shape == t.shape and np.all(np.isfinite(r)):
            xy_mse[i] = float(np.mean((r - t) ** 2))
    wav = np.asarray(waviness, dtype=np.float32)
    q33, q66, q90 = np.quantile(wav, [0.33, 0.66, 0.90])
    groups = {
        "all": np.ones(n, dtype=bool),
        "smooth_third": wav <= q33,
        "middle_third": (wav > q33) & (wav <= q66),
        "wavy_third": wav > q66,
        "waviest_10pct": wav >= q90,
    }

    def _strat(arr):
        valid = np.isfinite(arr)
        return {k: (float(np.mean(arr[m & valid])) if np.any(m & valid) else float("nan"))
                for k, m in groups.items()}

    summary = {"xy_mse": _strat(xy_mse), "shape_mse": _strat(shape_mse)}
    return summary, recon, shape_mse, xy_mse


# backward-compat alias (shape-only summary), some callers used this name
def shape_floor_by_waviness(ae, airfoils_renorm, waviness, device, batch_size=256):
    summary, recon, shape_mse, _ = floors_by_waviness(ae, airfoils_renorm, waviness, device, batch_size)
    return shape_mse, recon, summary["shape_mse"]


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
