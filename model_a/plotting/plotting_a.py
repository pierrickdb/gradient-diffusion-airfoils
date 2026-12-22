import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd

try:
    if __package__:
        from ..metrics import canonicalize_airfoil_loop
    else:
        raise ImportError
except Exception:
    try:
        from metrics import canonicalize_airfoil_loop
    except Exception:
        canonicalize_airfoil_loop = None


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


def renorm_airfoil(xy):
    pts = _normalize_xy(xy)
    if pts is None:
        return xy

    pts = np.asarray(pts, dtype=np.float32).copy()
    x = pts[0]
    y = pts[1]

    x = x - np.min(x)
    chord = max(float(np.max(x)), 1e-8)
    x = x / chord
    y = y / chord

    te_y = 0.5 * (y[0] + y[-1])
    y = y - te_y

    pts[0] = x
    pts[1] = y
    return pts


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
        if canonicalize and canonicalize_airfoil_loop is not None and pts.shape[1] >= 8:
            canon = canonicalize_airfoil_loop(pts)
            if canon is not None:
                pts = canon
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")



def shrink_and_shift_airfoil(xy, y_scale=0.16, y_shift=-0.013, x_scale=1.0, x_shift=0.0):
    pts = _normalize_xy(xy)
    if pts is None:
        return xy
    pts = np.asarray(pts, dtype=np.float32).copy()
    pts[0] = pts[0] * float(x_scale) + float(x_shift)
    pts[1] = pts[1] * float(y_scale) + float(y_shift)
    return pts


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
    im = ax.imshow(arr, aspect="auto", cmap="plasma", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def _plot_latent_overlay(ax, target_latent, ae_latent, gen_latent, title="latent reconstruction"):
    target_arr = _latent_to_2d(target_latent).reshape(-1)
    ae_arr = _latent_to_2d(ae_latent).reshape(-1)
    gen_arr = _latent_to_2d(gen_latent).reshape(-1)
    x = np.arange(target_arr.size, dtype=np.int32)

    ax.plot(x, target_arr, color="black", linewidth=1.3, label="target latent")
    ax.plot(x, ae_arr, color="#1f77b4", linewidth=1.1, alpha=0.9, label="AE roundtrip")
    ax.plot(x, gen_arr, color="#9467bd", linewidth=1.1, alpha=0.9, label="generated latent")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)
    ax.tick_params(axis="both", labelsize=7)
    ax.set_xlabel("latent index", fontsize=8)
    ax.set_ylabel("value", fontsize=8)


def train_test_loss_plot(
    train_csv_path,
    test_csv_path,
    save_path,
    title="Train vs Test Loss",
    y_max=0.1,
):
    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    if "epoch" in train_df.columns and "loss" in train_df.columns and len(train_df) > 0:
        ax.plot(train_df["epoch"], train_df["loss"], label="train", color="#1f77b4", linewidth=1.6)
    if "epoch" in test_df.columns and "loss" in test_df.columns and len(test_df) > 0:
        ax.plot(test_df["epoch"], test_df["loss"], label="test", color="#d62728", linewidth=1.6)

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0.0, float(y_max))
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def train_loss_plot(
    train_csv_path,
    save_path,
    title="Train Loss",
    y_max=0.1,
):
    train_df = pd.read_csv(train_csv_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    if "epoch" in train_df.columns and "loss" in train_df.columns and len(train_df) > 0:
        ax.plot(train_df["epoch"], train_df["loss"], label="train", color="#1f77b4", linewidth=1.6)

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0.0, float(y_max))
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)



def smooth_train_test_loss_plot(
    train_csv_path,
    test_csv_path,
    save_path,
    title="Smoothed Train vs Test Loss",
    y_max=0.1,
    window=200,
):
    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)
    if "epoch" not in train_df.columns or "loss" not in train_df.columns or len(train_df) == 0:
        return
    if "epoch" not in test_df.columns or "loss" not in test_df.columns or len(test_df) == 0:
        return

    train_smooth = train_df["loss"].rolling(window=int(window), min_periods=1).mean()
    test_smooth = test_df["loss"].rolling(window=int(window), min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_df["epoch"], train_smooth, label=f"train smooth ({int(window)})", color="#1f77b4", linewidth=1.8)
    ax.plot(test_df["epoch"], test_smooth, label=f"test smooth ({int(window)})", color="#d62728", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0.0, float(y_max))
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)



def _sample_reverse_chain(unet, sampler, c_scaled, init_latent, steps, device, alpha_fixed=None):
    x = torch.randn_like(init_latent)
    alpha = alpha_fixed.detach().clone().to(device) if alpha_fixed is not None else torch.randn(init_latent.shape[0], 1, device=device)
    snapshots = {}
    requested = {int(s) for s in steps}
    for i in range(sampler.T - 1, -1, -1):
        if i in requested:
            snapshots[i] = {"x": x.clone(), "alpha": alpha.clone()}
        t = torch.full((init_latent.shape[0],), i, device=device, dtype=torch.long)
        if alpha_fixed is not None and hasattr(sampler, "sample_airfoil_fixed_alpha"):
            x_pred, _ = unet.infer(x, alpha, c_scaled, init_latent, t)
            if sampler.pred_mode == "x0":
                x = sampler._ddim_step_x0(x, x_pred, t, sampler.schedule_x)
            else:
                x, _ = sampler.sample_timestep(unet, x, alpha, c_scaled, init_latent, t)
                alpha = alpha_fixed.detach().clone().to(device)
        else:
            x, alpha = sampler.sample_timestep(unet, x, alpha, c_scaled, init_latent, t)
    snapshots[0] = {"x": x.clone(), "alpha": alpha.clone()}
    return x, alpha, snapshots


def plot_bezier_autoencoder_reconstructions(
    x_batch,
    bae_model,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    n_samples: int = 5,
):
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(x_batch))
    if n <= 0:
        return
    indices = rng.choice(len(x_batch), size=n, replace=False)
    x_tensor = torch.from_numpy(np.asarray(x_batch[indices], dtype=np.float32)).to(device)
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        z = bae_model.encode(x_tensor, return_z=True, normalize_output=False, scale_input=True)
        recon_xy, _, _ = bae_model.decode_z(z, z_ae_mode=False, denormalize_output=True, normalized_data=False)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass
    recon_np = recon_xy.detach().cpu().numpy()

    fig, ax = plt.subplots(n, 2, figsize=(8, 2.4 * n))
    if n == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(indices):
        _plot_airfoil(ax[row, 0], np.asarray(x_batch[idx], dtype=np.float32), color="black")
        ax[row, 0].set_title(f"target {int(idx)}")
        _plot_airfoil(ax[row, 1], recon_np[row], color="#9467bd")
        ax[row, 1].set_title("Bezier AE recon")
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_bezier_target_control_points(
    x_batch,
    bae_model,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    n_samples: int = 5,
    selected_indices=None,
):
    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n = min(n_samples, len(x_batch))
        if n <= 0:
            return
        selected_indices = rng.choice(len(x_batch), size=n, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < len(x_batch)]
    if not selected_indices:
        return

    x_np = np.asarray(x_batch[selected_indices], dtype=np.float32)
    x_tensor = torch.from_numpy(x_np.copy()).to(device)
    x_tensor[:, 0, :] = (x_tensor[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
    x_tensor[:, 1, :] = (x_tensor[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        _, _, _, cp, w = bae_model.forward(x_tensor)
        recon_xy, _, _ = bae_model.decode(cp, w)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass

    cp_np = cp.detach().cpu().numpy().astype(np.float32)
    recon_np = recon_xy.detach().cpu().numpy().astype(np.float32)
    recon_np[:, 0, :] = recon_np[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    recon_np[:, 1, :] = recon_np[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])

    fig, ax = plt.subplots(len(selected_indices), 2, figsize=(9, 2.8 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    for row, idx in enumerate(selected_indices):
        true_xy = np.asarray(x_batch[idx], dtype=np.float32)
        learned_cp = cp_np[row].copy()
        learned_cp[0, :] = learned_cp[0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
        learned_cp[1, :] = learned_cp[1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
        recon_xy_row = recon_np[row]

        _plot_airfoil(ax[row, 0], true_xy, color="black")
        ax[row, 0].set_title(f"target xy {int(idx)}")

        _plot_airfoil(ax[row, 1], true_xy, color="#c7c7c7", linewidth=1.2)
        _plot_airfoil(ax[row, 1], recon_xy_row, color="#9467bd", linewidth=1.2, canonicalize=False)
        ax[row, 1].plot(learned_cp[0], learned_cp[1], color="#ff7f0e", linewidth=1.0, alpha=0.85)
        ax[row, 1].scatter(learned_cp[0], learned_cp[1], color="#ff7f0e", s=18, zorder=3)
        ax[row, 1].set_title("xy + learned control points")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_bezier_control_points_only(
    x_batch,
    bae_model,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    n_samples: int = 5,
    selected_indices=None,
):
    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n = min(n_samples, len(x_batch))
        if n <= 0:
            return
        selected_indices = rng.choice(len(x_batch), size=n, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < len(x_batch)]
    if not selected_indices:
        return

    x_np = np.asarray(x_batch[selected_indices], dtype=np.float32)
    x_tensor = torch.from_numpy(x_np.copy()).to(device)
    x_tensor[:, 0, :] = (x_tensor[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
    x_tensor[:, 1, :] = (x_tensor[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        _, _, _, cp, w = bae_model.forward(x_tensor)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass

    cp_np = cp.detach().cpu().numpy().astype(np.float32)
    w_np = w.detach().cpu().numpy().astype(np.float32)

    fig, ax = plt.subplots(len(selected_indices), 2, figsize=(9, 2.8 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    for row, idx in enumerate(selected_indices):
        true_xy = np.asarray(x_batch[idx], dtype=np.float32)
        learned_cp = cp_np[row].copy()
        learned_cp[0, :] = learned_cp[0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
        learned_cp[1, :] = learned_cp[1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])

        _plot_airfoil(ax[row, 0], true_xy, color="black")
        ax[row, 0].set_title(f"target xy {int(idx)}")

        ax[row, 1].plot(learned_cp[0], learned_cp[1], color="#ff7f0e", linewidth=1.0, alpha=0.85)
        sc = ax[row, 1].scatter(learned_cp[0], learned_cp[1], c=w_np[row, 0, :], cmap="YlOrRd", s=20, zorder=3)
        ax[row, 1].set_xlim(*AIRFOIL_XLIM)
        ax[row, 1].set_ylim(*AIRFOIL_YLIM)
        ax[row, 1].set_aspect("equal")
        ax[row, 1].axis("off")
        ax[row, 1].set_title("learned control polygon")

    fig.colorbar(sc, ax=ax[:, 1], fraction=0.025, pad=0.02, label="control point weight")
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_bezier_test_samples(
    x_batch,
    plot_dir,
    n_samples=5,
    seed: int = 42,
    prefix="target_bezier_test_a_new",
):
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(x_batch))
    if n <= 0:
        return
    indices = rng.choice(len(x_batch), size=n, replace=False)
    fig, ax = plt.subplots(1, n, figsize=(3.2 * n, 2.8))
    if n == 1:
        ax = [ax]
    for i, idx in enumerate(indices):
        _plot_airfoil(ax[i], np.asarray(x_batch[idx], dtype=np.float32), color="black")
        ax[i].set_title(f"idx {int(idx)}")
    plt.tight_layout()
    plt.savefig(plot_dir / f"{prefix}.png", dpi=200)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a_new(
    init_airfoils_xy,
    target_airfoils_xy,
    c_scaled_test,
    alpha_true_test,
    bae_model,
    sampler,
    unet,
    alpha_stats,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    selected_indices=None,
    alpha_generated_test=None,
    latent_mean_std=None,
):
    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n = min(5, len(target_airfoils_xy))
        selected_indices = rng.choice(len(target_airfoils_xy), size=n, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < len(target_airfoils_xy)]
    if not selected_indices:
        return

    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.5 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    with torch.no_grad():
        for row, idx in enumerate(selected_indices):
            init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
            c_scaled = torch.from_numpy(np.asarray(c_scaled_test[idx:idx + 1], dtype=np.float32)).to(device)
            init_latent = bae_model.encode(init_xy, return_z=True, normalize_output=False, scale_input=True)
            if latent_mean_std is not None:
                mean_t = torch.tensor(latent_mean_std[0], dtype=init_latent.dtype, device=init_latent.device)
                std_t = torch.tensor(latent_mean_std[1], dtype=init_latent.dtype, device=init_latent.device)
                init_latent_model = (init_latent - mean_t) / std_t
            else:
                init_latent_model = init_latent
            noise_x = torch.randn_like(init_latent_model)
            alpha_mean, alpha_std = alpha_stats
            alpha_condition = torch.tensor(
                [[(float(alpha_true_test[idx]) - alpha_mean) / alpha_std]],
                dtype=init_latent_model.dtype,
                device=device,
            )
            if hasattr(sampler, "sample_airfoil_fixed_alpha"):
                gen_latent_model, alpha_scaled = sampler.sample_airfoil_fixed_alpha(
                    unet, noise_x, alpha_condition, c_scaled, init_latent_model, T=sampler.T
                )
            else:
                noise_alpha = torch.randn(1, 1, device=device)
                gen_latent_model, alpha_scaled = sampler.sample_airfoil(
                    unet, noise_x, noise_alpha, c_scaled, init_latent_model, T=sampler.T
                )
            if latent_mean_std is not None:
                gen_latent = gen_latent_model * std_t + mean_t
            else:
                gen_latent = gen_latent_model
            gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False)
            alpha_pred = (alpha_scaled * alpha_std + alpha_mean).detach().cpu().numpy()
            alpha_label = (
                float(np.asarray(alpha_generated_test).reshape(-1)[idx])
                if alpha_generated_test is not None
                else float(alpha_pred[0])
            )
            alpha_label_name = "alpha sep" if alpha_generated_test is not None else "alpha fixed"

            _plot_airfoil(ax[row, 0], np.asarray(init_airfoils_xy[idx], dtype=np.float32), color="black")
            ax[row, 0].set_title("initial")
            target_np = renorm_airfoil(np.asarray(target_airfoils_xy[idx], dtype=np.float32))
            _plot_airfoil(ax[row, 1], target_np, color="black")
            ax[row, 1].set_title("target final")
            gen_np = renorm_airfoil(gen_xy[0].detach().cpu().numpy())
            _plot_airfoil(ax[row, 2], gen_np, color="#9467bd")
            if gen_np is not None and target_np is not None and gen_np.shape == target_np.shape:
                xy_mse = float(np.mean((gen_np - target_np) ** 2))
                ax[row, 2].set_title(f"generated final\nmse={xy_mse:.1e}")
            else:
                ax[row, 2].set_title("generated final")
            ax[row, 2].text(
                0.02,
                0.95,
                f"alpha true={float(alpha_true_test[idx]):.3f}\n{alpha_label_name}={alpha_label:.3f}",
                transform=ax[row, 2].transAxes,
                ha="left",
                va="top",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_tip_diagnostic_airfoils_a_new(
    init_airfoils_xy,
    target_airfoils_xy,
    c_scaled_test,
    alpha_true_test,
    bae_model,
    sampler,
    unet,
    alpha_stats,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    selected_indices=None,
    latent_mean_std=None,
):
    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n = min(5, len(target_airfoils_xy))
        selected_indices = rng.choice(len(target_airfoils_xy), size=n, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < len(target_airfoils_xy)]
    if not selected_indices:
        return

    fig, ax = plt.subplots(len(selected_indices), 5, figsize=(20, 2.7 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    with torch.no_grad():
        for row, idx in enumerate(selected_indices):
            init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
            target_xy = torch.from_numpy(np.asarray(target_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
            c_scaled = torch.from_numpy(np.asarray(c_scaled_test[idx:idx + 1], dtype=np.float32)).to(device)

            target_latent = bae_model.encode(target_xy, return_z=True, normalize_output=False, scale_input=True)
            ae_recon_xy, _, _ = bae_model.decode_z(
                target_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False
            )
            ae_roundtrip_latent = bae_model.encode(ae_recon_xy, return_z=True, normalize_output=False, scale_input=True)

            init_latent = bae_model.encode(init_xy, return_z=True, normalize_output=False, scale_input=True)
            if latent_mean_std is not None:
                mean_t = torch.tensor(latent_mean_std[0], dtype=init_latent.dtype, device=init_latent.device)
                std_t = torch.tensor(latent_mean_std[1], dtype=init_latent.dtype, device=init_latent.device)
                init_latent_model = (init_latent - mean_t) / std_t
            else:
                init_latent_model = init_latent
            noise_x = torch.randn_like(init_latent_model)
            alpha_mean, alpha_std = alpha_stats
            alpha_condition = torch.tensor(
                [[(float(alpha_true_test[idx]) - alpha_mean) / alpha_std]],
                dtype=init_latent_model.dtype,
                device=device,
            )
            if hasattr(sampler, "sample_airfoil_fixed_alpha"):
                gen_latent_model, alpha_scaled = sampler.sample_airfoil_fixed_alpha(
                    unet, noise_x, alpha_condition, c_scaled, init_latent_model, T=sampler.T
                )
            else:
                noise_alpha = torch.randn(1, 1, device=device)
                gen_latent_model, alpha_scaled = sampler.sample_airfoil(
                    unet, noise_x, noise_alpha, c_scaled, init_latent_model, T=sampler.T
                )
            if latent_mean_std is not None:
                gen_latent = gen_latent_model * std_t + mean_t
            else:
                gen_latent = gen_latent_model
            gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False)

            alpha_pred = (alpha_scaled * alpha_std + alpha_mean).detach().cpu().numpy()

            target_np = renorm_airfoil(np.asarray(target_airfoils_xy[idx], dtype=np.float32))
            ae_np = renorm_airfoil(ae_recon_xy[0].detach().cpu().numpy())
            gen_np = renorm_airfoil(gen_xy[0].detach().cpu().numpy())

            _plot_airfoil(ax[row, 0], target_np, color="black")
            ax[row, 0].set_title("target final")

            _plot_airfoil(ax[row, 1], ae_np, color="#1f77b4")
            if target_np is not None and ae_np is not None and target_np.shape == ae_np.shape:
                tip_idx = int(np.argmin(target_np[0]))
                ae_tip_l2 = float(np.linalg.norm(ae_np[:, tip_idx] - target_np[:, tip_idx]))
            else:
                ae_tip_l2 = float("nan")
            ax[row, 1].set_title(f"AE recon final\ntip l2={ae_tip_l2:.4f}" if np.isfinite(ae_tip_l2) else "AE recon final")

            _plot_airfoil(ax[row, 2], gen_np, color="#9467bd")
            if target_np is not None and gen_np is not None and target_np.shape == gen_np.shape:
                tip_idx = int(np.argmin(target_np[0]))
                gen_tip_l2 = float(np.linalg.norm(gen_np[:, tip_idx] - target_np[:, tip_idx]))
            else:
                gen_tip_l2 = float("nan")
            ax[row, 2].set_title(f"generated final\ntip l2={gen_tip_l2:.4f}" if np.isfinite(gen_tip_l2) else "generated final")
            ax[row, 2].text(
                0.02,
                0.95,
                f"alpha true={float(alpha_true_test[idx]):.3f}\nalpha gen={float(alpha_pred[0]):.3f}",
                transform=ax[row, 2].transAxes,
                ha="left",
                va="top",
                fontsize=8,
            )

            ae_latent_mse = float(np.mean((target_latent[0].detach().cpu().numpy() - ae_roundtrip_latent[0].detach().cpu().numpy()) ** 2))
            gen_latent_mse = float(np.mean((target_latent[0].detach().cpu().numpy() - gen_latent[0].detach().cpu().numpy()) ** 2))
            latent_ax = ax[row, 3]
            _plot_latent_overlay(
                latent_ax,
                target_latent[0].detach().cpu().numpy(),
                ae_roundtrip_latent[0].detach().cpu().numpy(),
                gen_latent[0].detach().cpu().numpy(),
                title=f"latent reconstruction\nae mse={ae_latent_mse:.4e}, gen mse={gen_latent_mse:.4e}",
            )
            if row == 0:
                latent_ax.legend(loc="upper right", fontsize=7)

            zoom_ax = ax[row, 4]
            if target_np is not None:
                zoom_ax.plot(target_np[0], target_np[1], color="black", linewidth=1.6, label="target")
            if ae_np is not None:
                zoom_ax.plot(ae_np[0], ae_np[1], color="#1f77b4", linewidth=1.4, label="AE recon")
            if gen_np is not None:
                zoom_ax.plot(gen_np[0], gen_np[1], color="#9467bd", linewidth=1.4, label="generated")
            zoom_ax.set_title("tip zoom")
            zoom_ax.grid(True, alpha=0.2)
            zoom_ax.set_aspect("equal")

            valid_curves = [
                curve for curve in (target_np, ae_np, gen_np)
                if curve is not None and np.all(np.isfinite(curve))
            ]
            if valid_curves:
                x_all = np.concatenate([curve[0] for curve in valid_curves], axis=0)
                y_all = np.concatenate([curve[1] for curve in valid_curves], axis=0)
                tip_x = float(np.min(x_all))
                x_mask = x_all <= tip_x + 0.10
                y_mask = y_all[x_mask] if np.any(x_mask) else y_all
                y_min = float(np.min(y_mask))
                y_max = float(np.max(y_mask))
                y_pad = max(0.006, 0.10 * (y_max - y_min + 1e-6))
                zoom_ax.set_xlim(max(-0.005, tip_x - 0.002), min(0.12, tip_x + 0.10))
                zoom_ax.set_ylim(y_min - y_pad, y_max + y_pad)
            if row == 0:
                zoom_ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_bezier_chain_comparison_a_new(
    init_airfoils_xy,
    target_airfoils_xy,
    c_scaled_test,
    bae_model,
    sampler,
    unet,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
    forward_steps=(),
    backward_steps=(999, 350, 5, 0),
    latent_mean_std=None,
    alpha_true=None,
    alpha_stats=None,
):
    idx = max(0, min(idx, len(init_airfoils_xy) - 1))
    init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    target_xy = torch.from_numpy(np.asarray(target_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    c_scaled = torch.from_numpy(np.asarray(c_scaled_test[idx:idx + 1], dtype=np.float32)).to(device)

    with torch.no_grad():
        init_latent = bae_model.encode(init_xy, return_z=True, normalize_output=False, scale_input=True)
        target_latent = bae_model.encode(target_xy, return_z=True, normalize_output=False, scale_input=True)
        init_recon_xy, _, _ = bae_model.decode_z(
            init_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False
        )

    # The DDM operates in standardized latent space, while the Bezier AE decoder
    # expects raw latent control parameters. Low-t panels should therefore decode
    # raw latents. For high-t panels, keep the older diagnostic decode so the plot
    # visibly communicates that those states are heavily noised.
    raw_decode_max_t = 5
    if latent_mean_std is not None:
        mean_t = torch.tensor(latent_mean_std[0], dtype=init_latent.dtype, device=init_latent.device)
        std_t = torch.tensor(latent_mean_std[1], dtype=init_latent.dtype, device=init_latent.device)
        init_latent_model = (init_latent - mean_t) / std_t
    else:
        mean_t = std_t = None
        init_latent_model = init_latent

    def _to_raw_latent(z):
        return z * std_t + mean_t if latent_mean_std is not None else z

    def _to_model_latent(z):
        return (z - mean_t) / std_t if latent_mean_std is not None else z

    target_latent_model = _to_model_latent(target_latent)

    alpha_fixed = None
    if alpha_true is not None and alpha_stats is not None:
        alpha_mean, alpha_std = alpha_stats
        alpha_fixed = torch.tensor(
            [[(float(alpha_true) - alpha_mean) / alpha_std]],
            dtype=init_latent_model.dtype,
            device=device,
        )

    with torch.no_grad():
        final_latent, _, reverse_snapshots = _sample_reverse_chain(
            unet=unet,
            sampler=sampler,
            c_scaled=c_scaled,
            init_latent=init_latent_model,
            steps=backward_steps,
            device=device,
            alpha_fixed=alpha_fixed,
        )

    backward_items = []
    for step in backward_steps:
        step_i = min(max(int(step), 0), sampler.T - 1)
        snap = reverse_snapshots.get(step_i)
        if snap is None:
            continue
        decode_latent = _to_raw_latent(snap["x"]) if step_i <= raw_decode_max_t else snap["x"]
        with torch.no_grad():
            xy, _, _ = bae_model.decode_z(
                decode_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False
            )
        backward_items.append(
            (
                f"reverse t={int(step)}",
                renorm_airfoil(xy[0].detach().cpu().numpy()),
                snap["x"][0].detach().cpu().numpy(),
            )
        )

    final_latent_raw = _to_raw_latent(final_latent)
    with torch.no_grad():
        final_decoded_xy, _, _ = bae_model.decode_z(
            final_latent_raw, z_ae_mode=False, denormalize_output=True, normalized_data=False
        )

    init_xy_plot = renorm_airfoil(init_xy[0].detach().cpu().numpy())
    target_xy_plot = renorm_airfoil(target_xy[0].detach().cpu().numpy())
    init_recon_xy_plot = renorm_airfoil(init_recon_xy[0].detach().cpu().numpy())

    # Heatmaps are shown in the standardized (model) space so the noise level is
    # comparable across the chain and the Gaussian noise is visible at high t.
    # Layout shows the actual Model-A inference chain. There is no meaningful
    # generated airfoil trajectory in the forward noising process, so only the
    # reverse DDPM/DDIM denoising states are shown.
    columns = [("initial", init_xy_plot, init_latent_model[0].detach().cpu().numpy())]
    columns.extend(backward_items)
    columns.append(("xy reconstruction", renorm_airfoil(final_decoded_xy[0].detach().cpu().numpy()), final_latent[0].detach().cpu().numpy()))
    columns.append(("xy target", target_xy_plot, target_latent_model[0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(2.8 * len(columns), 5.6))
    if len(columns) == 1:
        ax = np.asarray([[ax[0]], [ax[1]]])

    for j, (title, xy, latent) in enumerate(columns):
        if title in {"initial", "xy target"}:
            color = "black"
        else:
            color = "#9467bd"   # purple reverse / generated
        _plot_airfoil(ax[0, j], xy, color=color, canonicalize=False)
        ax[0, j].set_title(title)
        _plot_latent_heatmap(ax[1, j], latent, title="latent map")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)
