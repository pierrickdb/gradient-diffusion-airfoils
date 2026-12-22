from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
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

from .utils import pick_device
from .diag_analyse import load_from_checkpoint
from .plotting import (_decode_z, _plot_airfoil, _plot_latent_heatmap,
                       COLOR_INITIAL, COLOR_REVERSE, AIRFOIL_XLIM, AIRFOIL_YLIM)
from .metrics import renorm_airfoil, save_json

def _case_order(pairs):
    case = np.asarray(pairs["case_nums_np"]); slc = np.asarray(pairs["slice_curr_np"])
    order = {}
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]
        order[int(cn)] = idx[np.argsort(slc[idx])]
    return order

def _step_rollout_order(idx_seq, pairs, cfg):
    step = int(getattr(cfg, "step", 1) or 1)
    if step <= 1 or len(idx_seq) <= 1:
        return idx_seq

    slice_curr = np.asarray(pairs["slice_curr_np"])
    slice_next = np.asarray(pairs["slice_next_np"])
    idx_seq = np.asarray(idx_seq, dtype=np.int64)
    by_curr = {int(slice_curr[i]): int(i) for i in idx_seq}
    final_next = int(np.max(slice_next[idx_seq]))

    selected = []
    current = int(np.min(slice_curr[idx_seq]))
    while current in by_curr:
        i = by_curr[current]
        selected.append(i)
        current = int(slice_next[i])
        if current >= final_next:
            break

    if selected and int(slice_next[selected[-1]]) < final_next:
        final_candidates = [int(i) for i in idx_seq if int(slice_next[i]) == final_next]
        if final_candidates:
            bridge = max(final_candidates, key=lambda i: int(slice_curr[i]))
            if bridge not in selected:
                selected.append(bridge)

    return np.asarray(selected or idx_seq, dtype=np.int64)

def _raw_grad(z, z_prev, z_prev2, cfg):
    if getattr(cfg, "gradient_mode", "prev_delta") == "bwd2":
        return (3.0 * z - 4.0 * z_prev + z_prev2) / 2.0
    return z - z_prev

@torch.no_grad()
def rollout_case(ae, net, ddpm, idx_seq, pairs, ds, stats, cfg, device, ddim_steps=5, delta_clip=0.0):
    g_mean = torch.as_tensor(stats["g_mean"], dtype=torch.float32, device=device)
    g_std = torch.as_tensor(stats["g_std"], dtype=torch.float32, device=device)
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    idx_seq = _step_rollout_order(idx_seq, pairs, cfg)

    first = int(idx_seq[0])
    z = torch.as_tensor(pairs["z_current"][first], dtype=torch.float32, device=device).unsqueeze(0)
    z_initial = z.clone()

    grad0_raw = torch.as_tensor(pairs["grad_z"][first], dtype=torch.float32, device=device).unsqueeze(0)
    z_prev = z - grad0_raw
    z_prev2 = z_prev.clone()

    zc, npnts = z.shape[1], z.shape[2]
    latents = [z.clone()]
    for step in idx_seq:
        item = ds[int(step)]
        c = item["c"].to(device).unsqueeze(0)
        alpha = item["alpha"].to(device).unsqueeze(0)
        grad_norm = (_raw_grad(z, z_prev, z_prev2, cfg) - g_mean) / g_std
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
        if delta_clip and delta_clip > 0.0:
            step_l2 = delta.flatten(1).norm(dim=1)
            scale = torch.clamp(delta_clip / (step_l2 + 1e-9), max=1.0).view(-1, *([1] * (delta.ndim - 1)))
            delta = delta * scale
        z_prev2 = z_prev
        z_prev = z
        z = z + delta
        latents.append(z.clone())
    true_final = np.asarray(pairs["next_airfoils_np"][int(idx_seq[-1])], dtype=np.float32)
    return latents, true_final

def _final_xy_mse(ae, latent_final, true_final_np, cfg):
    gen = renorm_airfoil(_decode_z(ae, latent_final, cfg)[0])
    tru = renorm_airfoil(true_final_np)
    if gen is None or tru is None or gen.shape != tru.shape:
        return float("nan")
    return float(np.mean((gen - tru) ** 2))

@torch.no_grad()
def rollout_eval(ae, net, ddpm, ds, pairs, stats, cfg, device, ddim_steps=5, delta_clip=0.0):
    order = _case_order(pairs)
    xy = []
    for cn in order:
        lat, tf = rollout_case(ae, net, ddpm, order[cn], pairs, ds, stats, cfg, device, ddim_steps, delta_clip)
        xy.append(_final_xy_mse(ae, lat[-1], tf, cfg))
    xy = np.asarray(xy, dtype=float); v = xy[np.isfinite(xy)]
    f = (lambda g: float(g)) if v.size else (lambda g: float("nan"))
    return {
        "n_cases": int(len(order)), "delta_clip": float(delta_clip), "ddim_steps": int(ddim_steps),
        "rollout_final_xy_mse_mean": f(np.mean(v)) if v.size else float("nan"),
        "rollout_final_xy_mse_median": f(np.median(v)) if v.size else float("nan"),
        "rollout_final_xy_rmse": f(np.sqrt(np.mean(v))) if v.size else float("nan"),
        "rollout_final_xy_mse_p90": f(np.percentile(v, 90)) if v.size else float("nan"),
        "rollout_final_xy_mse_max": f(np.max(v)) if v.size else float("nan"),
    }

@torch.no_grad()
def plot_rollout(ae, net, ddpm, ds, pairs, stats, cfg, device, out_png,
                 n_cases=4, n_snapshots=5, n_select=48, ddim_steps=5, seed=42, delta_clip=0.0):
    """Roll out a sample of cases, pick `n_cases` spanning the final-mse spread, and
    render each as a chainplot-style row: initial (black) | n_snapshots rollout steps
    (purple, last = generated final) | true final (black) as its own column."""
    order = _case_order(pairs)
    cases = list(order)
    rng = np.random.default_rng(seed)
    sel = cases if len(cases) <= n_select else list(rng.choice(cases, size=n_select, replace=False))

    rolled = {}
    for cn in sel:
        lat, tf = rollout_case(ae, net, ddpm, order[cn], pairs, ds, stats, cfg, device, ddim_steps, delta_clip)
        rolled[cn] = (lat, tf, _final_xy_mse(ae, lat[-1], tf, cfg))

    valid = [cn for cn in sel if np.isfinite(rolled[cn][2])]
    valid.sort(key=lambda cn: rolled[cn][2])
    if len(valid) >= n_cases:
        picks = [valid[int(round(q * (len(valid) - 1)))] for q in np.linspace(0, 1, n_cases)]
    else:
        picks = valid or sel[:n_cases]
    picks = list(dict.fromkeys(picks))

    case_nums = np.asarray(pairs.get("case_nums_np", np.zeros(len(ds), dtype=np.int64)))
    slice_curr = np.asarray(pairs.get("slice_curr_np", np.full(len(ds), -1, dtype=np.int64)))
    slice_next = np.asarray(pairs.get("slice_next_np", np.full(len(ds), -1, dtype=np.int64)))
    ncols = 2 + int(n_snapshots)
    fig, ax = plt.subplots(2 * len(picks), ncols, figsize=(2.3 * ncols, 2.7 * 2 * len(picks)))
    ax = np.asarray(ax).reshape(2 * len(picks), ncols)
    for a in ax.ravel():
        a.axis("off")
    for r, cn in enumerate(picks):
        lat, tf, mse = rolled[cn]
        first_pair, last_pair = int(order[cn][0]), int(order[cn][-1])
        tf_latent = np.asarray(pairs["z_next"][last_pair], dtype=np.float32)
        sc = int(slice_curr[first_pair])
        K = len(lat) - 1
        steps = np.unique(np.linspace(1, K, int(n_snapshots)).round().astype(int))
        while len(steps) < int(n_snapshots):
            steps = np.append(steps, K)
        steps = steps[: int(n_snapshots)]

        cols = [(f"initial\ncase {cn}\nslice_num = {sc}", renorm_airfoil(_decode_z(ae, lat[0], cfg)[0]),
                 COLOR_INITIAL, lat[0][0].detach().cpu().numpy())]
        for k in steps:
            step_idx = max(0, min(int(k) - 1, len(order[cn]) - 1))
            sn = int(slice_next[int(order[cn][step_idx])])
            lbl = f"generated\nslice_num = {sn}" if int(k) == K else f"slice_num = {sn}"
            cols.append((lbl, renorm_airfoil(_decode_z(ae, lat[int(k)], cfg)[0]),
                         COLOR_REVERSE, lat[int(k)][0].detach().cpu().numpy()))
        final_slice = int(slice_next[last_pair])
        cols.append((f"true final\nslice_num = {final_slice}", renorm_airfoil(tf), COLOR_INITIAL, tf_latent))
        for cidx, (title, xy, color, latent) in enumerate(cols[:ncols]):
            a = ax[2 * r, cidx]
            if xy is not None:
                a.plot(xy[0], xy[1], color=color, linewidth=1.4)
            a.set_title(title, fontsize=9)
            a.set_aspect("equal", adjustable="box")
            a.set_xlim(*AIRFOIL_XLIM); a.set_ylim(*AIRFOIL_YLIM)
            _plot_latent_heatmap(ax[2 * r + 1, cidx], latent, title="latent map")
        ax[2 * r, 0].text(-0.30, 0.5, f"xy_mse\n{mse:.2e}", transform=ax[2 * r, 0].transAxes,
                          fontsize=8, ha="right", va="center")
    fig.suptitle(f"Rollout (DDIM-{ddim_steps}): initial → rollout steps → generated   vs   true final  "
                 f"(airfoil + latent map per row)  ·  {len(picks)} cases", fontsize=11)
    fig.tight_layout(rect=(0.04, 0, 1, 0.96))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180); plt.close(fig)

    summary = {
        "n_cases_rolled": int(len(sel)),
        "rollout_final_xy_mse_mean": float(np.nanmean([rolled[cn][2] for cn in sel])),
        "rollout_final_xy_rmse": float(np.sqrt(np.nanmean([rolled[cn][2] for cn in sel]))),
        "rollout_final_xy_mse_median": float(np.nanmedian([rolled[cn][2] for cn in sel])),
        "selected_cases": [int(c) for c in picks],
        "ddim_steps": int(ddim_steps),
    }
    return summary

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=str, default=None, help="output dir (default <ckpt>/../plots)")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--n_cases", type=int, default=4)
    p.add_argument("--n_snapshots", type=int, default=6)
    p.add_argument("--ddim_steps", type=int, default=5)
    p.add_argument("--delta_clip", type=float, default=0.075,
                   help="cap each rollout step's raw-latent L2 (model_b uses 0.075; 0 = off). "
                        "0.075 matches/beats model_b's rollout; set 0.0 to disable.")
    p.add_argument("--ae_checkpoint", type=str, default=None,
                   help="override AE checkpoint path stored in the DDM checkpoint")
    p.add_argument("--rollout_eval", action="store_true",
                   help="also run the full-set rollout xy_mse over ALL cases (model_b-comparable)")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = pick_device(args.device) if args.device else pick_device("cuda")
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(
        args.checkpoint,
        device,
        args.data_dir,
        ae_checkpoint=args.ae_checkpoint,
    )
    out_dir = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "rollout_inference.png"
    print(f"[rollout] checkpoint={args.checkpoint}  device={device}  out={out_png}  test_pairs={len(test_ds)}  delta_clip={args.delta_clip}")
    summary = plot_rollout(ae, net, ddpm, test_ds, test_pairs, stats, cfg, device, out_png,
                           n_cases=args.n_cases, n_snapshots=args.n_snapshots,
                           ddim_steps=args.ddim_steps, delta_clip=args.delta_clip)
    save_json(summary, out_dir / "rollout_summary.json")
    print(f"[rollout] saved {out_png}")
    print(f"[rollout] (4-case sample) final xy_mse mean={summary['rollout_final_xy_mse_mean']:.3e} "
          f"median={summary['rollout_final_xy_mse_median']:.3e}")
    if args.rollout_eval:
        ev = rollout_eval(ae, net, ddpm, test_ds, test_pairs, stats, cfg, device, args.ddim_steps, args.delta_clip)
        save_json(ev, out_dir / f"rollout_eval_clip{args.delta_clip}.json")

if __name__ == "__main__":
    main()
