"""Evaluation plots for the gradient-conditioned delta diffusion model.

These mirror the model_a plots (chain plot + true_vs_reconstruction),
adapted to this model, whose diffused quantity is the *latent step*
``delta_z = z_next - z_current`` rather than the absolute airfoil latent.

Column meaning of the inference chain plot:
    z_i | z_i + noisy delta_z_t | z_i + predicted delta_z | z_{i+5}
The noisy column is a diffusion-corrupted latent update, not an optimization step.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import scienceplots
    plt.style.use("science")
except Exception:
    pass

from .metrics import renorm_airfoil, canonicalize_airfoil_loop

AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)

COLOR_INITIAL = "black"
COLOR_FORWARD = "#2ca02c"
COLOR_REVERSE = "#9467bd"
COLOR_AE = "#1f77b4"

def _normalize_xy(xy):
    pts = np.asarray(xy, dtype=np.float32)
    if pts.ndim != 2:
        return None
    if pts.shape[0] == 2:
        return pts
    if pts.shape[1] == 2:
        return pts.T
    return None

def _plot_airfoil(ax, xy, color="black", linewidth=1.5, canonicalize=True):
    pts = _normalize_xy(xy)
    if pts is None:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        if canonicalize and pts.shape[1] >= 8:
            canon = canonicalize_airfoil_loop(pts)
            if canon is not None:
                pts = canon
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")

def _latent_to_2d(latent):
    arr = np.asarray(latent, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3:
        arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
    elif arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 0:
        arr = arr.reshape(1, 1)
    return arr

def _plot_latent_heatmap(ax, latent, title="latent map"):
    arr = _latent_to_2d(latent)
    vmax = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
    if vmax < 1e-8:
        vmax = 1.0
    ax.imshow(arr, aspect="auto", cmap="plasma", vmin=-vmax, vmax=vmax)
    ax.set_box_aspect(1)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

@torch.no_grad()
def _decode_z(ae, z, cfg):
    try:
        ae.change_auto_batch(True)
    except Exception:
        pass
    xy = ae.decode_z(z, z_ae_mode=cfg.z_ae_mode, normalized_data=cfg.normalize_z, denormalize_output=True)[0]
    try:
        ae.change_auto_batch(False)
    except Exception:
        pass
    return xy.detach().cpu().numpy().astype(np.float32)

def _stat_tensor(stats, key, like):
    return torch.as_tensor(stats[key], dtype=like.dtype, device=like.device)

def _gather_batch(ds, indices, keys, device):
    return {k: torch.stack([ds[i][k] for i in indices]).to(device) for k in keys}

@torch.no_grad()
def _reverse_chain_with_snapshots(ddpm, unet, shape, grad, z_current, c, alpha, snapshot_steps, device):
    """Reverse DDPM sampling for the delta latent, capturing snapshots at requested t."""
    unet.eval()
    x = torch.randn(shape, device=device)
    requested = {int(s) for s in snapshot_steps}
    snapshots = {}
    for i in reversed(range(ddpm.timesteps)):
        if i in requested:
            snapshots[i] = x.clone()
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        out = unet(x, grad, z_current, c, alpha, t)
        beta = ddpm.betas[i]
        alpha_i = ddpm.alphas[i]
        alpha_bar = ddpm.alpha_bars[i]

        eps = ddpm._eps_from_out(out, x, alpha_bar) if hasattr(ddpm, "_eps_from_out") else out
        x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
        if i > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)
    snapshots[0] = x.clone()
    return x, snapshots

@torch.no_grad()
def plot_ae_reconstructions(ae, airfoils_np, cfg, device, out_png, seed=42, n_samples=5):
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(airfoils_np))
    if n <= 0:
        return
    indices = rng.choice(len(airfoils_np), size=n, replace=False)
    x = torch.from_numpy(np.asarray(airfoils_np[indices], dtype=np.float32)).to(device)
    try:
        ae.change_auto_batch(True)
    except Exception:
        pass
    z = ae.encode(x, z_ae_mode=cfg.z_ae_mode, normalize_output=cfg.normalize_z)
    recon = _decode_z(ae, z, cfg)

    fig, ax = plt.subplots(n, 2, figsize=(8, 2.4 * n))
    if n == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(indices):
        _plot_airfoil(ax[row, 0], np.asarray(airfoils_np[idx], dtype=np.float32), color="black")
        ax[row, 0].set_title(f"target {int(idx)}")
        _plot_airfoil(ax[row, 1], recon[row], color=COLOR_AE)
        ax[row, 1].set_title("Bezier AE recon")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)

@torch.no_grad()
def plot_true_vs_generated(ae, unet, ddpm, ds, pairs, stats, cfg, device, out_png,
                           selected_indices=None, selected_case_indices=None, selected_case_nums=None,
                           use_rollout_final=False, rollout_ddim_steps=5, rollout_delta_clip=0.075,
                           seed=42, n_samples=5):
    n_total = len(ds)
    if n_total == 0:
        return
    case_nums = np.asarray(pairs.get("case_nums_np", np.arange(n_total, dtype=np.int64)), dtype=np.int64)
    if selected_case_indices is not None:
        unique_cases = np.unique(case_nums)
        selected_case_nums = [
            int(unique_cases[int(i)])
            for i in selected_case_indices
            if 0 <= int(i) < len(unique_cases)
        ]

    if selected_case_nums is not None:
        selected_case_nums = [int(c) for c in selected_case_nums]
        selected_indices = []
        for case_num in selected_case_nums:
            pos = np.where(case_nums == case_num)[0]
            if pos.size:
                selected_indices.append(int(pos[np.argmin(np.asarray(pairs["slice_curr_np"])[pos])]))

    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n = min(n_samples, n_total)
        selected_indices = rng.choice(n_total, size=n, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < n_total]
    if not selected_indices:
        return

    torch.manual_seed(int(seed))
    n = len(selected_indices)
    if use_rollout_final:
        from .rollout import _case_order, rollout_case

        order = _case_order(pairs)
        rows = []
        for idx in selected_indices:
            case_num = int(case_nums[idx])
            if case_num not in order:
                continue
            latents, _ = rollout_case(
                ae, unet, ddpm, order[case_num], pairs, ds, stats, cfg, device,
                ddim_steps=int(rollout_ddim_steps), delta_clip=float(rollout_delta_clip),
            )
            first_idx = int(order[case_num][0])
            last_idx = int(order[case_num][-1])
            target_xy = np.asarray(pairs["next_airfoils_np"][last_idx], dtype=np.float32)
            generated_xy = renorm_airfoil(_decode_z(ae, latents[-1], cfg)[0])
            target_renorm = renorm_airfoil(target_xy)
            xy_mse = (
                float(np.mean((generated_xy - target_renorm) ** 2))
                if generated_xy is not None and target_renorm is not None and generated_xy.shape == target_renorm.shape
                else float("nan")
            )
            rows.append({
                "case_num": case_num,
                "initial_xy": np.asarray(pairs["initial_airfoils_np"][first_idx], dtype=np.float32),
                "target_xy": target_xy,
                "generated_xy": generated_xy,
                "xy_mse": xy_mse,
                "slice_start": int(np.asarray(pairs["slice_curr_np"])[first_idx]),
                "slice_final": int(np.asarray(pairs["slice_next_np"])[last_idx]),
            })
        if not rows:
            return
    else:
        z_channels, n_points = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
        batch = _gather_batch(ds, selected_indices, ["grad", "z_current", "c", "alpha"], device)
        delta_norm = ddpm.sample(unet, (n, z_channels, n_points), batch["grad"], batch["z_current"], batch["c"], batch["alpha"])
        d_mean = _stat_tensor(stats, "d_mean", delta_norm)
        d_std = _stat_tensor(stats, "d_std", delta_norm)
        z_pred = batch["z_current"] + delta_norm * d_std + d_mean
        gen_xy = _decode_z(ae, z_pred, cfg)
        current_xy = pairs["current_airfoils_np"]
        next_xy = pairs["next_airfoils_np"]
        rows = [
            {
                "case_num": int(case_nums[idx]),
                "initial_xy": np.asarray(current_xy[idx], dtype=np.float32),
                "target_xy": np.asarray(next_xy[idx], dtype=np.float32),
                "generated_xy": renorm_airfoil(gen_xy[row]),
                "slice_start": int(np.asarray(pairs.get("slice_curr_np", np.full(n_total, -1)))[idx]),
                "slice_final": int(np.asarray(pairs.get("slice_next_np", np.full(n_total, -1)))[idx]),
            }
            for row, idx in enumerate(selected_indices)
        ]

    n_rows = len(rows)
    fig, ax = plt.subplots(n_rows, 3, figsize=(12, 2.5 * n_rows))
    if n_rows == 1:
        ax = np.asarray([ax])
    for row, item in enumerate(rows):
        _plot_airfoil(ax[row, 0], item["initial_xy"], color="black")
        ax[row, 0].set_title(f"initial\ncase {item['case_num']}")
        _plot_airfoil(ax[row, 1], item["target_xy"], color="black")
        ax[row, 1].set_title(f"target final\ns{item['slice_final']}")
        _plot_airfoil(ax[row, 2], item["generated_xy"], color=COLOR_REVERSE)
        rollout_title = f"generated rollout\n(clipping = {float(rollout_delta_clip):g})"
        if use_rollout_final and np.isfinite(item.get("xy_mse", float("nan"))):
            ax[row, 2].set_title(f"{rollout_title}\ns{item['slice_final']} mse={item['xy_mse']:.1e}")
        else:
            ax[row, 2].set_title(f"{rollout_title}\ns{item['slice_final']}" if use_rollout_final else "generated final")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    if use_rollout_final:
        msg = ", ".join(
            f"case {r['case_num']}: s{r['slice_start']}->s{r['slice_final']} mse={r.get('xy_mse', float('nan')):.3e}"
            for r in rows
        )
        print(f"[plot] true_vs_generated rollout endpoints: {msg}")

@torch.no_grad()
def plot_chain_comparison(ae, unet, ddpm, ds, pairs, stats, cfg, device, out_png,
                          idx=0, forward_steps=(0, 5, 350, 999), backward_steps=(999, 350, 5, 0), seed=42):
    n_total = len(ds)
    if n_total == 0:
        return
    idx = max(0, min(int(idx), n_total - 1))
    torch.manual_seed(int(seed))

    item = ds[idx]
    grad = item["grad"][None].to(device)
    z_current = item["z_current"][None].to(device)
    c = item["c"][None].to(device)
    alpha = item["alpha"][None].to(device)
    delta0_norm = item["delta"][None].to(device)
    z_channels, n_points = ds.delta_norm.shape[1], ds.delta_norm.shape[2]

    d_mean = _stat_tensor(stats, "d_mean", z_current)
    d_std = _stat_tensor(stats, "d_std", z_current)

    def _decode_step(delta_norm_step):
        z = z_current + delta_norm_step * d_std + d_mean
        return renorm_airfoil(_decode_z(ae, z, cfg)[0])

    current_xy = renorm_airfoil(np.asarray(pairs["current_airfoils_np"][idx], dtype=np.float32))
    next_xy = renorm_airfoil(np.asarray(pairs["next_airfoils_np"][idx], dtype=np.float32))

    forward_items = []
    for step in forward_steps:
        step_i = min(max(int(step), 0), ddpm.timesteps - 1)
        t = torch.tensor([step_i], device=device, dtype=torch.long)
        noisy_delta, _ = ddpm.q_sample(delta0_norm, t)
        forward_items.append((f"forward t={int(step)}", _decode_step(noisy_delta), noisy_delta[0].detach().cpu().numpy()))

    _, snapshots = _reverse_chain_with_snapshots(
        ddpm, unet, (1, z_channels, n_points), grad, z_current, c, alpha, backward_steps, device
    )
    backward_items = []
    for step in backward_steps:
        step_i = min(max(int(step), 0), ddpm.timesteps - 1)
        snap = snapshots.get(step_i)
        if snap is None:
            continue
        backward_items.append((f"backward t={int(step)}", _decode_step(snap), snap[0].detach().cpu().numpy()))

    final_delta = snapshots[0]
    generated_xy = _decode_step(final_delta)

    zero_delta = np.zeros((z_channels, n_points), dtype=np.float32)
    columns = [("initial (current)", current_xy, zero_delta)]
    columns.extend(forward_items)
    columns.extend(backward_items)
    columns.append(("xy reconstruction", generated_xy, final_delta[0].detach().cpu().numpy()))
    columns.append(("xy target (next)", next_xy, delta0_norm[0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(2.8 * len(columns), 5.6))
    if len(columns) == 1:
        ax = np.asarray([[ax[0]], [ax[1]]])
    for j, (title, xy, latent) in enumerate(columns):
        if title.startswith("initial") or title.startswith("xy target"):
            color = COLOR_INITIAL
        elif title.startswith("forward"):
            color = COLOR_FORWARD
        else:
            color = COLOR_REVERSE
        _plot_airfoil(ax[0, j], xy, color=color, canonicalize=False)
        ax[0, j].set_title(title)
        _plot_latent_heatmap(ax[1, j], latent, title="delta latent")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)

@torch.no_grad()
def plot_ddim_delta_sampler_chain(ae, unet, ddpm, ds, pairs, stats, cfg, device, out_png,
                                  idx=0, case_num=None, slice_curr_value=None,
                                  sampler_steps=(999, 500, 350, 5), seed=42):
    n_total = len(ds)
    if n_total == 0:
        return
    if case_num is not None:
        case_nums = np.asarray(pairs.get("case_nums_np", np.zeros(n_total, dtype=np.int64)))
        slice_curr = np.asarray(pairs.get("slice_curr_np", np.full(n_total, -1, dtype=np.int64)))
        pos = np.where(case_nums == int(case_num))[0]
        if slice_curr_value is not None:
            exact = pos[slice_curr[pos] == int(slice_curr_value)]
            if exact.size:
                pos = exact
        pos = pos[np.argsort(slice_curr[pos])]
        if pos.size:
            idx = int(pos[len(pos) // 2])
            print(f"[plot] DDIM sampler case {int(case_num)}: idx={idx} slice_curr={int(slice_curr[idx])}")
        else:
            print(f"[plot] DDIM sampler case {int(case_num)} not found; falling back to idx={idx}")
    idx = max(0, min(int(idx), n_total - 1))
    torch.manual_seed(int(seed))

    item = ds[idx]
    grad = item["grad"][None].to(device)
    z_current = item["z_current"][None].to(device)
    c = item["c"][None].to(device)
    alpha = item["alpha"][None].to(device)
    delta0_norm = item["delta"][None].to(device)
    z_channels, n_points = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    z_initial = item.get("z_initial")
    z_from_initial = item.get("z_from_initial")
    if z_initial is not None:
        z_initial = z_initial[None].to(device)
    if z_from_initial is not None:
        z_from_initial = z_from_initial[None].to(device)

    d_mean = _stat_tensor(stats, "d_mean", z_current)
    d_std = _stat_tensor(stats, "d_std", z_current)

    raw_decode_max_t = 5

    def _decode_delta(delta_norm_step, t_step=None):
        # Low-t/final panels should show the real generated airfoil:
        # z_current + denormalized delta_z. High-t panels are diagnostic: decode
        # the model-space noisy delta directly, analogous to Model A's chain plot,
        # so the visible airfoil reflects how noisy the sampler state still is.
        if t_step is not None and int(t_step) > raw_decode_max_t:
            z = z_current + delta_norm_step
        else:
            z = z_current + delta_norm_step * d_std + d_mean
        return renorm_airfoil(_decode_z(ae, z, cfg)[0])

    current_xy = renorm_airfoil(np.asarray(pairs["current_airfoils_np"][idx], dtype=np.float32))
    next_xy = renorm_airfoil(np.asarray(pairs["next_airfoils_np"][idx], dtype=np.float32))

    seq = [min(max(int(s), 0), ddpm.timesteps - 1) for s in sampler_steps]
    seq = sorted(set(seq), reverse=True)
    if not seq or seq[0] != ddpm.timesteps - 1:
        seq = [ddpm.timesteps - 1] + seq
    if seq[-1] != 0:
        seq = seq + [0]

    x = torch.randn((1, z_channels, n_points), device=device)
    columns = [("initial (current)\nairfoil", current_xy, COLOR_INITIAL,
                np.zeros((z_channels, n_points), dtype=np.float32))]

    x0_pred = None
    for pos, t in enumerate(seq[:-1]):
        columns.append((f"t={t}", _decode_delta(x, t_step=t), COLOR_REVERSE, x[0].detach().cpu().numpy()))

        t_prev = int(seq[pos + 1])
        tt = torch.full((1,), int(t), device=device, dtype=torch.long)
        self_cond = ddpm._self_condition_input(
            unet, x, grad, z_current, c, alpha, tt,
            z_initial=z_initial, z_from_initial=z_from_initial,
        )
        out = ddpm._model(
            unet, x, grad, z_current, c, alpha, tt,
            self_cond=self_cond,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )
        a_bar = ddpm.alpha_bars[int(t)]
        a_bar_prev = ddpm.alpha_bars[t_prev]
        x0_pred = ddpm._x0_from_out(out, x, a_bar)
        eps = ddpm._eps_from_out(out, x, a_bar)
        x = torch.sqrt(a_bar_prev) * x0_pred + torch.sqrt(
            torch.clamp(1.0 - a_bar_prev, min=0.0)
        ) * eps

    if x0_pred is None:
        x0_pred = x
    columns.append(("initial +\n$x_0$ pred", _decode_delta(x0_pred), COLOR_REVERSE,
                    x0_pred[0].detach().cpu().numpy()))
    columns.append(("target (next)", next_xy, COLOR_INITIAL,
                    delta0_norm[0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(2.45 * len(columns), 5.4))
    ax = np.asarray(ax).reshape(2, len(columns))
    for j, (title, xy, color, latent) in enumerate(columns):
        _plot_airfoil(ax[0, j], xy, color=color, canonicalize=False)
        ax[0, j].set_title(title, fontsize=9)
        heat_title = "zero delta" if j == 0 else ("true delta_z" if j == len(columns) - 1 else "delta sample")
        _plot_latent_heatmap(ax[1, j], latent, title=heat_title)
    fig.suptitle("Generating delta with DDIM sampler", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[plot] {out_png}")

@torch.no_grad()
def plot_chainplot_inference(ae, unet, ddpm, ds, pairs, stats, cfg, device, out_png,
                             case_num=None, n_steps=3, forward_steps=(0, 5, 350, 999),
                             n_reverse=3, seed=42, slice_range=None):
    n_total = len(ds)
    if n_total == 0:
        return
    torch.manual_seed(int(seed))
    case_nums = np.asarray(pairs.get("case_nums_np", np.zeros(n_total, dtype=np.int64)))
    slice_curr = np.asarray(pairs.get("slice_curr_np", np.full(n_total, -1, dtype=np.int64)))
    slice_next = np.asarray(pairs.get("slice_next_np", np.full(n_total, -1, dtype=np.int64)))

    rng = np.random.default_rng(int(seed))
    if case_num is not None:
        pos = np.where(case_nums == int(case_num))[0]
        pos = pos[np.argsort(slice_curr[pos])]
        if slice_range is not None:
            lo, hi = slice_range
            pos = pos[(slice_curr[pos] >= int(lo)) & (slice_curr[pos] < int(hi))]
            sel = [int(p) for p in (pos[: int(n_steps)] if n_steps else pos)]
        else:
            k = min(int(n_steps), len(pos)) or 1
            sel = sorted({int(pos[int(round(p))]) for p in np.linspace(0, len(pos) - 1, k)})
        if not sel and len(np.where(case_nums == int(case_num))[0]):
            sel = [int(np.where(case_nums == int(case_num))[0][0])]
    else:
        uniq = np.unique(case_nums)
        rng.shuffle(uniq)
        depths = np.linspace(0.15, 0.85, int(n_steps))
        sel = []
        for cse, frac in zip(uniq[: int(n_steps)], depths):
            pos = np.where(case_nums == cse)[0]
            if pos.size:
                sel.append(int(pos[int(round(frac * (len(pos) - 1)))]))

    if not sel:
        print(f"[plot] chainplot skipped (no rows for case_num={case_num} slice_range={slice_range})")
        return

    z_channels, n_points = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    d_mean = _stat_tensor(stats, "d_mean", torch.zeros(1, device=device))
    d_std = _stat_tensor(stats, "d_std", torch.zeros(1, device=device))
    T = ddpm.timesteps
    positive_forward_steps = [int(s) for s in forward_steps if int(s) > 0]
    noisy_t = min(max(max(positive_forward_steps) if positive_forward_steps else T - 1, 0), T - 1)

    n_rows = len(sel)
    n_cols = 4
    fig, ax = plt.subplots(2 * n_rows, n_cols, figsize=(2.4 * n_cols, 2.7 * 2 * n_rows))
    ax = np.asarray(ax).reshape(2 * n_rows, n_cols)
    for a in ax.ravel():
        a.axis("off")

    for r, idx in enumerate(sel):
        item = ds[idx]
        grad = item["grad"][None].to(device)
        z_current = item["z_current"][None].to(device)
        c = item["c"][None].to(device)
        alpha = item["alpha"][None].to(device)
        delta0 = item["delta"][None].to(device)
        z_next = torch.as_tensor(ds.z_next[idx], dtype=torch.float32, device=device)[None]
        cse, sc, sn = int(case_nums[idx]), int(slice_curr[idx]), int(slice_next[idx])

        def _abs_z(dn):
            return z_current + dn * d_std + d_mean

        def _decode_abs(z_abs):
            return renorm_airfoil(_decode_z(ae, z_abs, cfg)[0])

        def _col(label, heatmap_label, dn, color, z_display=None):
            z_abs = z_display if z_display is not None else _abs_z(dn)
            return (label, heatmap_label, _decode_abs(z_abs), color, dn[0].detach().cpu().numpy())

        noisy_delta, _ = ddpm.q_sample(delta0, torch.tensor([noisy_t], device=device, dtype=torch.long))

        _, snaps = _reverse_chain_with_snapshots(
            ddpm, unet, (1, z_channels, n_points), grad, z_current, c, alpha, [0], device)
        pred_delta = snaps[0]

        cols = [
            (f"$z_i$\ncase {cse} · s{sc}", "current z_i", _decode_abs(z_current), COLOR_INITIAL,
             z_current[0].detach().cpu().numpy()),
            _col(f"$z_i$ + noisy $\\Delta z_t$\nt={noisy_t}", "noisy delta_z_t",
                 noisy_delta, COLOR_FORWARD),
            _col("$z_i$ + predicted $\\Delta z$", "predicted delta_z",
                 pred_delta, COLOR_REVERSE),
            (f"$z_{{i+5}}$ target\ns{sn}", "true delta_z", _decode_abs(z_next), COLOR_INITIAL,
             delta0[0].detach().cpu().numpy()),
        ]

        for cidx, (title, heatmap_title, xy, color, latent) in enumerate(cols):
            a = ax[2 * r, cidx]
            if xy is not None:
                a.plot(xy[0], xy[1], color=color, linewidth=1.4)
            a.set_title(title, fontsize=9)
            a.set_aspect("equal", adjustable="box")
            _plot_latent_heatmap(ax[2 * r + 1, cidx], latent, title=heatmap_title)

    fig.suptitle("Gradient-DDPM inference: noisy update vs denoised update", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[plot] {out_png}")
