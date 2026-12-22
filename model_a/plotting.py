"""
Plotting helpers still used by the active diffusion training loop.
"""

import os

import matplotlib.pyplot as plt
import torch

try:
    import scienceplots  # noqa: F401

    plt.style.use("science")
except Exception:
    pass


def show_tensor_image(image, scale=(-0.11, 0.14), noscale=False, cpw_mode=False, s=0.5, ax=None):
    if len(image.shape) == 3:
        image = image[0, :, :].cpu().numpy()

    if cpw_mode:
        if ax is not None:
            ax.scatter(image[1, :], image[2, :], c=image[0, :], s=s, cmap="viridis")
        else:
            plt.scatter(image[1, :], image[2, :], c=image[0, :], s=s, cmap="viridis")
    else:
        if ax is not None:
            ax.scatter(image[0, :], image[1, :], s=s, c="k")
        else:
            plt.scatter(image[0, :], image[1, :], s=s, c="k")


def sample_plot_image(
    model,
    epoch,
    sample_timestep_fcn,
    bae_model,
    num_images=6,
    T=100,
    animation_mode=False,
    dims=(1, 3, 30),
    save=True,
    save_path=os.path.join("..", "results", "videos", "diffusion_training"),
    c=None,
    device="cpu",
    seed=None,
    figsize=(20, 3),
    s=2.0,
    alpha_mean_std=None,
    airfoil_init=None,
    xlim_dec=[-0.005, 1.005],
    ylim_dec=[-0.3, 0.3],
    dpi=800,
    modeled=False,
    latent_mean_std=None,
):
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)

        if modeled:
            image = airfoil_init.detach().cpu().to(device)
        else:
            image = torch.randn(dims, device=device)

        alpha = torch.randn(dims[0], 1, device=device)
        timesteps_full = list(range(T - 1, -1, -1))
        timesteps_plot = set(torch.linspace(0, T - 1, num_images, dtype=torch.int64).flip(0).tolist())
        bae_model.to(device)

        if not animation_mode:
            fig, ax = plt.subplots(2, num_images, figsize=figsize)

        plot_id = 0
        for idx in timesteps_full:
            t = torch.full((1,), idx, device=device, dtype=torch.long)
            image, alpha = sample_timestep_fcn(model, image, alpha, c, airfoil_init, t, t_mask=None)

            if idx not in timesteps_plot:
                continue

            image_plt = image.detach().clone().cpu()
            alpha_plt = alpha.detach().clone().cpu().numpy()
            if alpha_plt.shape[0] > 1:
                alpha_plt = alpha_plt.mean()
            if alpha_mean_std is not None:
                alpha_plt = alpha_plt * alpha_mean_std[1] + alpha_mean_std[0]

            if not animation_mode:
                ax[0, plot_id].axis("off")
                show_tensor_image(image_plt, noscale=True, cpw_mode=True, s=s, ax=ax[0, plot_id])
                ax[0, plot_id].set_title(r"t=" + str(int(idx)) + r", $\alpha$=" + str(round(float(alpha_plt[0][0]), 2)))
                ax[0, plot_id].axis("equal")
                if plot_id == 0:
                    plt.colorbar(ax[0, plot_id].collections[0], ax=ax[0, plot_id], location="left")
            else:
                plt.figure(figsize=figsize)
                plt.axis("off")
                plt.axis("equal")
                plt.title(r"t=" + str(int(idx)) + r", $\alpha$=" + str(round(float(alpha_plt[0][0]), 2)))
                show_tensor_image(image_plt, noscale=True, cpw_mode=True, s=s)
                plt.savefig(os.path.join(save_path, f"latent_space_{plot_id}.png"), dpi=dpi, bbox_inches="tight")
                plt.clf()

            try:
                bae_model.change_auto_batch(True)
            except Exception:
                pass
            image_decode = image_plt.to(device)
            if latent_mean_std is not None:
                mean_t = torch.tensor(latent_mean_std[0], dtype=image_decode.dtype, device=image_decode.device)
                std_t = torch.tensor(latent_mean_std[1], dtype=image_decode.dtype, device=image_decode.device)
                image_decode = image_decode * std_t + mean_t
            decoded_airfoil_noised = bae_model.decode_z(image_decode, z_ae_mode=False, denormalize_output=True, normalized_data=False)[0]
            try:
                bae_model.change_auto_batch(False)
            except Exception:
                pass

            if not animation_mode:
                ax[1, plot_id].axis("equal")
                ax[1, plot_id].axis("off")
                ax[1, plot_id].plot(decoded_airfoil_noised[0, 0, :].cpu().detach().numpy(), decoded_airfoil_noised[0, 1, :].cpu().detach().numpy(), "k.")
                ax[1, plot_id].set_xlim(xlim_dec)
                ax[1, plot_id].set_ylim(ylim_dec)
            else:
                plt.figure(figsize=figsize)
                plt.plot(decoded_airfoil_noised[0, 0, :].cpu().detach().numpy(), decoded_airfoil_noised[0, 1, :].cpu().detach().numpy(), "k.")
                plt.title(r"t=" + str(idx) + r", $\alpha$=" + str(round(float(alpha_plt[0][0]), 2)))
                plt.axis("equal")
                plt.axis("off")
                plt.xlim(xlim_dec)
                plt.ylim(ylim_dec)
                plt.savefig(os.path.join(save_path, f"airfoil_{plot_id}.png"), dpi=dpi, bbox_inches="tight")
                plt.clf()

            plot_id += 1

        if save and not animation_mode:
            plt.savefig(save_path + f"epoch_{epoch}.png")
        plt.show()
