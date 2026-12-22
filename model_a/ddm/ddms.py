import importlib.util
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

_plot_file = Path(__file__).resolve().parents[1] / "plotting.py"
_plot_spec = importlib.util.spec_from_file_location("model_a_plotting_file", _plot_file)
_plot_mod = importlib.util.module_from_spec(_plot_spec)
assert _plot_spec.loader is not None
_plot_spec.loader.exec_module(_plot_mod)
sample_plot_image = _plot_mod.sample_plot_image


def denormalize_array(x, mean_std):
    mean, std = mean_std
    return x * np.asarray(std, dtype=np.float32) + np.asarray(mean, dtype=np.float32)


def denormalize_tensor(x, mean_std):
    mean, std = mean_std
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=x.device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=x.device)
    return x * std_t + mean_t


class DDM:

    def __init__(
        self,
        unet: nn.Module,
        sampler,
        bae_model: nn.Module,
        params_mean_std=None,
        aoas_mean_std=None,
        name: str | None = None,
        weights: tuple = (1, 1),
        apply_reg: bool = False,
        reg_factor: float = 1e-3,
        reg_exp: float = 2,
        punish_tail_crossing: bool = False,
        geom_reg_weight: float = 0.0,
        lower_surface_weight: float = 1.0,
        decoded_thickness_weight: float = 0.0,
        decoded_thickness_le_weight: float = 1.0,
        decoded_thickness_le_x: float = 0.35,
        decoded_upper_curvature_weight: float = 0.0,
        decoded_upper_curvature_x: float = 0.6,
        decoded_front_contour_weight: float = 0.0,
        decoded_front_contour_x: float = 0.30,
        decoded_front_contour_lower_weight: float = 1.0,
        tip_loss_weight: float = 0.0,
        tip_loss_n_neighbors: int = 2,
        loss_type: str = "mse",
        huber_delta: float = 1.0,
        opt_lr: float = 1e-3,
        opt_betas: tuple = (0.5, 0.99),
        opt_eps: float = 1e-8,
        opt_weight_decay: float = 0.0,
        lr_scheduler: str = "None",
        ReduceLROnPlateau_mode: str = "min",
        ReduceLROnPlateau_factor: float = 0.1,
        ReduceLROnPlateau_patience: int = 10,
        checkpoint: str | None = None,
        train_mode: bool = True,
        latent_mean_std=None,
        pred_mode: str = "epsilon",
    ):
        self.unet = unet
        self.sampler = sampler
        self.bae_model = bae_model
        self.bae_model.eval()
        self.name = name

        self.weights = weights
        self.apply_reg = apply_reg
        self.reg_factor = reg_factor
        self.reg_exp = reg_exp
        self.punish_tail_crossing = punish_tail_crossing
        self.geom_reg_weight = geom_reg_weight
        self.lower_surface_weight = lower_surface_weight
        self.decoded_thickness_weight = decoded_thickness_weight
        self.decoded_thickness_le_weight = decoded_thickness_le_weight
        self.decoded_thickness_le_x = decoded_thickness_le_x
        self.decoded_upper_curvature_weight = decoded_upper_curvature_weight
        self.decoded_upper_curvature_x = decoded_upper_curvature_x
        self.decoded_front_contour_weight = decoded_front_contour_weight
        self.decoded_front_contour_x = decoded_front_contour_x
        self.decoded_front_contour_lower_weight = decoded_front_contour_lower_weight
        self.tip_loss_weight = float(tip_loss_weight)
        self.tip_loss_n_neighbors = int(tip_loss_n_neighbors)
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.elapsed_time = 0.0

        self.stats = self._init_stats()
        self.params_mean_std = None
        self.aoas_mean_std = None
        self.latent_mean_std = latent_mean_std

        self.opt = torch.optim.Adam(self.unet.parameters(), lr=opt_lr, betas=opt_betas, eps=opt_eps, weight_decay=opt_weight_decay)
        self.lr_scheduler = lr_scheduler
        self.pred_mode = str(pred_mode)
        self.scheduler = self._build_scheduler(
            scheduler_name=lr_scheduler,
            ReduceLROnPlateau_mode=ReduceLROnPlateau_mode,
            ReduceLROnPlateau_factor=ReduceLROnPlateau_factor,
            ReduceLROnPlateau_patience=ReduceLROnPlateau_patience,
        )

        if checkpoint:
            self.load(checkpoint, train_mode)

        if self.params_mean_std is None:
            self._setup_stats(params_mean_std, aoas_mean_std)

    def _init_stats(self):
        return {
            "epoch": 0,
            "current_loss": 0,
            "test_loss": np.array([]),
            "train_loss": np.array([]),
            "test_loss_x": np.array([]),
            "test_loss_AoA": np.array([]),
            "test_loss_mean_reg": np.array([]),
            "test_loss_epoch": np.array([]),
            "train_loss_epoch": np.array([]),
        }

    def _build_scheduler(self, scheduler_name: str, **kwargs):
        if scheduler_name == "None":
            return None

        if scheduler_name == "ReduceLROnPlateau":
            try:
                return torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.opt,
                    mode=kwargs["ReduceLROnPlateau_mode"],
                    factor=kwargs["ReduceLROnPlateau_factor"],
                    patience=kwargs["ReduceLROnPlateau_patience"],
                    verbose=True,
                )
            except TypeError:
                return torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.opt,
                    mode=kwargs["ReduceLROnPlateau_mode"],
                    factor=kwargs["ReduceLROnPlateau_factor"],
                    patience=kwargs["ReduceLROnPlateau_patience"],
                )

        raise ValueError("Invalid learning rate scheduler")

    def _setup_stats(self, params_mean_std, aoas_mean_std):
        if params_mean_std is None:
            params_mean_std = (0, 1)
            print("Warning: Using the default (0,1) mean and std for the parameters. Make sure this is what you want.")
        if aoas_mean_std is None:
            aoas_mean_std = (0, 1)
            print("Warning: Using the default (0,1) mean and std for the AoA. Make sure this is what you want.")
        self.params_mean_std = params_mean_std
        self.aoas_mean_std = aoas_mean_std

    #returns huber or mse loss. 
    def _base_loss(self, pred, target):
        if self.loss_type == "huber":
            return F.huber_loss(pred, target, delta=self.huber_delta)
        return F.mse_loss(pred, target)

    def _base_loss_per_sample(self, pred, target):
        reduction_dims = tuple(range(1, pred.ndim))
        if self.loss_type == "huber":
            loss = F.huber_loss(pred, target, delta=self.huber_delta, reduction="none")
        else:
            loss = F.mse_loss(pred, target, reduction="none")
        return loss.mean(dim=reduction_dims) if reduction_dims else loss

    def _decode_latent(self, latent, target_latent=None):
        old_auto_batch = getattr(self.bae_model, "auto_batch", False)
        try:
            self.bae_model.change_auto_batch(True)
        except Exception:
            pass

        try:
            latent_decode = self._denormalize_latent(latent)
            target_decode = self._denormalize_latent(target_latent) if target_latent is not None else None
            decoded = self.bae_model.decode_z(
                latent_decode,
                z_ae_mode=False,
                denormalize_output=True,
                normalized_data=False,
            )[0]
            target_decoded = None
            if target_decode is not None:
                target_decoded = self.bae_model.decode_z(
                    target_decode,
                    z_ae_mode=False,
                    denormalize_output=True,
                    normalized_data=False,
                )[0]
        finally:
            try:
                self.bae_model.change_auto_batch(old_auto_batch)
            except Exception:
                pass

        return decoded, target_decoded

    def _denormalize_latent(self, latent):
        if latent is None or self.latent_mean_std is None:
            return latent
        mean, std = self.latent_mean_std
        mean_t = torch.as_tensor(mean, dtype=latent.dtype, device=latent.device)
        std_t = torch.as_tensor(std, dtype=latent.dtype, device=latent.device)
        return latent * std_t + mean_t

    def _get_x0_pred(self, x_noisy, x_noise_pred, t):
        """Recover clean x0 estimate from epsilon prediction using the DDIM formula."""
        if self.pred_mode == "x0":
            return x_noise_pred
        schedule = self.sampler.schedule_x
        B = x_noisy.shape[0]
        alpha_t = (
            schedule.alphas_cumprod.to(x_noisy.device)
            .gather(-1, t.to(x_noisy.device))
            .reshape(B, *((1,) * (len(x_noisy.shape) - 1)))
        )
        sqrt_alpha_t    = torch.sqrt(alpha_t)
        sqrt_1m_alpha_t = torch.sqrt(1.0 - alpha_t).clamp(min=1e-8)
        return (x_noisy - sqrt_1m_alpha_t * x_noise_pred) / sqrt_alpha_t

    def _compute_reg_term(self, x_noisy, x_noise_pred, t, x_target, sample_weight=None):
        need_decode = (
            self.apply_reg
            or self.punish_tail_crossing
            or self.geom_reg_weight > 0
            or self.decoded_thickness_weight > 0
            or self.decoded_front_contour_weight > 0
            or self.tip_loss_weight > 0
        )
        if not need_decode:
            return torch.tensor(0.0, device=x_noisy.device)

        # Use x0_pred for all geometry supervision (cleaner than DDPM posterior)
        x_denoised = self._get_x0_pred(x_noisy, x_noise_pred, t)
        need_target = self.geom_reg_weight > 0 or self.decoded_thickness_weight > 0 or self.decoded_front_contour_weight > 0 or self.tip_loss_weight > 0
        target_for_geom = x_target if need_target else None
        x_decoded, target_decoded = self._decode_latent(x_denoised, target_for_geom)

        reg_term = torch.tensor(0.0, device=x_noisy.device)

        if self.apply_reg:
            reg_term = (
                torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)
                * torch.exp(-self.reg_exp * (t.unsqueeze(-1) / self.sampler.T))
            ).mean()

        if self.geom_reg_weight > 0 and target_decoded is not None:
            target_y = target_decoded[:, 1, :]
            y_mid = 0.5 * (
                target_y.max(dim=1, keepdim=True).values
                + target_y.min(dim=1, keepdim=True).values
            )
            point_weights = torch.where(
                target_y <= y_mid,
                torch.full_like(target_y, self.lower_surface_weight),
                torch.ones_like(target_y),
            ).unsqueeze(1)
            # Geometry supervision is only meaningful once the latent is fairly denoised.
            # Applying it at large timesteps can explode because decoded intermediate latents
            # are far outside the AE manifold.
            geom_mask = (t < 0.15 * self.sampler.T).float().view(-1, 1, 1)
            geom_diff = F.huber_loss(x_decoded, target_decoded, delta=0.05, reduction="none")
            geom_per_sample = (geom_diff * point_weights * geom_mask).mean(dim=(1, 2))
            geom_active = torch.clamp(geom_mask.mean(dim=(1, 2)), min=0.0, max=1.0)
            geom_denom = torch.clamp(geom_active.sum(), min=1.0)
            geom_term = (geom_per_sample.sum() / geom_denom)
            reg_term = reg_term + self.geom_reg_weight * geom_term

        if self.decoded_thickness_weight > 0 and target_decoded is not None:
            y_pred = x_decoded[:, 1, :]
            y_true = target_decoded[:, 1, :]
            thickness_pred = y_pred - torch.flip(y_pred, dims=[1])
            thickness_true = y_true - torch.flip(y_true, dims=[1])

            x_pred = 0.5 * (x_decoded[:, 0, :] + torch.flip(x_decoded[:, 0, :], dims=[1]))
            lead_mask = (x_pred <= self.decoded_thickness_le_x).float()
            point_weights = 1.0 + (self.decoded_thickness_le_weight - 1.0) * lead_mask

            geom_mask = (t < 0.15 * self.sampler.T).float()
            if self.loss_type == "huber":
                thickness_diff = F.huber_loss(
                    thickness_pred,
                    thickness_true,
                    delta=0.01,
                    reduction="none",
                )
            else:
                thickness_diff = F.mse_loss(thickness_pred, thickness_true, reduction="none")
            thickness_per_sample = (thickness_diff * point_weights).mean(dim=1)
            if sample_weight is not None:
                weight_norm = torch.clamp(sample_weight.mean(), min=1e-8)
                thickness_per_sample = thickness_per_sample * sample_weight / weight_norm
            thickness_active = torch.clamp(geom_mask.sum(), min=1.0)
            thickness_term = (thickness_per_sample * geom_mask).sum() / thickness_active
            reg_term = reg_term + self.decoded_thickness_weight * thickness_term

        if self.decoded_upper_curvature_weight > 0 and target_decoded is not None:
            x_mid = 0.5 * (x_decoded[:, 0, :] + torch.flip(x_decoded[:, 0, :], dims=[1]))
            upper_y = x_decoded[:, 1, :]
            upper_d2 = upper_y[:, 2:] - 2.0 * upper_y[:, 1:-1] + upper_y[:, :-2]
            upper_x_mid = x_mid[:, 1:-1]
            upper_mask = (upper_x_mid <= self.decoded_upper_curvature_x).float()
            upper_per_sample = ((upper_d2 ** 2) * upper_mask).sum(dim=1) / torch.clamp(upper_mask.sum(dim=1), min=1.0)
            geom_mask = (t < 0.15 * self.sampler.T).float()
            if sample_weight is not None:
                weight_norm = torch.clamp(sample_weight.mean(), min=1e-8)
                upper_per_sample = upper_per_sample * sample_weight / weight_norm
            upper_active = torch.clamp(geom_mask.sum(), min=1.0)
            upper_term = (upper_per_sample * geom_mask).sum() / upper_active
            reg_term = reg_term + self.decoded_upper_curvature_weight * upper_term

        if self.decoded_front_contour_weight > 0 and target_decoded is not None:
            x_mid = 0.5 * (x_decoded[:, 0, :] + torch.flip(x_decoded[:, 0, :], dims=[1]))
            front_mask = (x_mid <= self.decoded_front_contour_x).float()
            contour_weights = 1.0 + (self.decoded_front_contour_lower_weight - 1.0) * (x_decoded[:, 1, :] <= 0.0).float()
            if self.loss_type == "huber":
                front_diff = F.huber_loss(x_decoded, target_decoded, delta=0.01, reduction="none")
            else:
                front_diff = F.mse_loss(x_decoded, target_decoded, reduction="none")
            front_point_weights = (front_mask * contour_weights).unsqueeze(1)
            front_per_sample = (front_diff * front_point_weights).sum(dim=(1, 2)) / torch.clamp(front_point_weights.sum(dim=(1, 2)), min=1.0)
            geom_mask = (t < 0.15 * self.sampler.T).float()
            if sample_weight is not None:
                weight_norm = torch.clamp(sample_weight.mean(), min=1e-8)
                front_per_sample = front_per_sample * sample_weight / weight_norm
            front_active = torch.clamp(geom_mask.sum(), min=1.0)
            front_term = (front_per_sample * geom_mask).sum() / front_active
            reg_term = reg_term + self.decoded_front_contour_weight * front_term

        if self.punish_tail_crossing:
            lead_slice = int(x_decoded.shape[2] / 8)
            y_diff = x_decoded[:, 1, 1:lead_slice] - torch.flip(x_decoded, [2])[:, 1, 1:lead_slice]
            tail_term = torch.where(y_diff < 0, torch.pow(y_diff, 2), torch.zeros_like(y_diff)).mean(axis=1)
            tail_term = torch.where(t < 0.25 * self.sampler.T, tail_term, torch.zeros_like(tail_term)).mean()
            reg_term = reg_term + tail_term

        if self.tip_loss_weight > 0 and target_decoded is not None:
            # Leading-edge tip loss: penalise error at the tip point and its n_neighbors
            # neighbours on each side (upper + lower shoulder).
            # Applied only at low-noise steps (t < 0.15*T) where x0_pred is reliable.
            B = x_decoded.shape[0]
            N = x_decoded.shape[2]
            n = self.tip_loss_n_neighbors
            tip_idx = torch.argmin(target_decoded[:, 0, :], dim=1)  # [B]
            # collect indices: tip ± n_neighbors, clamped to valid range
            offsets = torch.arange(-n, n + 1, device=x_decoded.device)   # [-n,..,0,..,n]
            tip_region = (tip_idx.unsqueeze(1) + offsets.unsqueeze(0)).clamp(0, N - 1)  # [B, 2n+1]
            # gather x,y for tip region from both pred and target
            idx_exp = tip_region.unsqueeze(1).expand(B, 2, 2 * n + 1)   # [B, 2, 2n+1]
            tip_pred_pts = x_decoded.gather(2, idx_exp)       # [B, 2, 2n+1]
            tip_true_pts = target_decoded.gather(2, idx_exp)  # [B, 2, 2n+1]
            tip_sq_err = ((tip_pred_pts - tip_true_pts) ** 2).mean(dim=(1, 2))  # [B]
            geom_mask = (t < 0.15 * self.sampler.T).float()
            tip_active = torch.clamp(geom_mask.sum(), min=1.0)
            tip_term = (tip_sq_err * geom_mask).sum() / tip_active
            reg_term = reg_term + self.tip_loss_weight * tip_term

        return reg_term

    def _step_epoch_scheduler(self):
        if self.scheduler is not None and self.lr_scheduler != "ReduceLROnPlateau":
            self.scheduler.step()

    def _step_plateau_scheduler(self, metric):
        if self.scheduler is not None and self.lr_scheduler == "ReduceLROnPlateau":
            self.scheduler.step(metric)

    def _plot_samples(self, epoch, dataloader_test, save_plots, plot_intvl, save_dir_plots, device, **kwargs):
        if epoch % plot_intvl != 0:
            return

        self.unet.eval()
        try:
            idx = kwargs.get("idx")
            if idx is None:
                plot_seed = kwargs.get("plot_seed", 0)
                np.random.seed(plot_seed)
                idx = np.random.randint(0, len(dataloader_test))

            plot_images = kwargs.get("plot_images", 3)
            modeled = kwargs.get("modeled", False)
            batch = next(iter(dataloader_test))
            save_path_plots = os.path.join(save_dir_plots, f"epoch_{epoch}")

            with torch.no_grad():
                cond = batch[2][idx].unsqueeze(0).to(device).float()
                x_init = batch[3][idx].unsqueeze(0).to(device)
                cond_raw = denormalize_array(cond.cpu().numpy(), self.params_mean_std)
                print(
                    f"Parameters: Mach = {cond_raw[0,0]:.2f}, Re = {cond_raw[0,1]:.2f}, "
                    f"Cl = {cond_raw[0,2]:.2f}, Area = {cond_raw[0,3]:.2f}"
                )
                sample_plot_image(
                    self.unet,
                    epoch,
                    self.sampler.sample_timestep,
                    self.bae_model,
                    num_images=plot_images,
                    T=self.sampler.T,
                    dims=(1, x_init.shape[1], x_init.shape[2]),
                    save=save_plots,
                    save_path=save_path_plots,
                    c=cond,
                    device=device,
                    alpha_mean_std=self.aoas_mean_std,
                    airfoil_init=x_init,
                    xlim_dec=[-0.005, 1.005],
                    ylim_dec=[-0.125, 0.125],
                    modeled=modeled,
                    latent_mean_std=self.latent_mean_std,
                )
        finally:
            self.unet.train()

    def save(self, save_dir, **kwargs):
        torch.save(
            {
                "unet": self.unet,
                "sampler": self.sampler,
                "bae_model": self.bae_model,
                "optimizer": self.opt.state_dict(),
                "stats": self.stats,
                "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
                "params_mean_std": self.params_mean_std,
                "aoas_mean_std": self.aoas_mean_std,
            },
            os.path.join(save_dir, self.name + ".pth"),
        )

    def load(self, checkpoint, train_mode):
        ckp = torch.load(checkpoint)
        print(ckp.keys())
        self.unet = ckp["unet"]
        if train_mode:
            self.unet.train()
        else:
            self.unet.eval()

        self.opt.load_state_dict(ckp["optimizer"])
        if self.scheduler is not None and ckp.get("scheduler") is not None:
            self.scheduler.load_state_dict(ckp["scheduler"])

        self.stats = ckp["stats"]
        try:
            self.params_mean_std = ckp["params_mean_std"]
            self.aoas_mean_std = ckp["aoas_mean_std"]
        except Exception:
            print("Warning: Could not load the mean and std values from the checkpoint. Make sure to set them manually.")
        print(f"Loaded model from {checkpoint}")

    #-----------------------training of ddpm the model---------------------------------------------------------------------------------------------
    def train(self,dataset_train,dataset_test,device,epochs,save,save_intvl,save_dir,save_plots,plot_intvl,stats_intvl,batch_train="full",batch_test="full",**kwargs,):
        if isinstance(save_dir, list):
            save_dir = os.path.join(*save_dir)

        save_dir_plots = os.path.join(save_dir, self.name + "_plots")
        if save_plots and not os.path.exists(save_dir_plots):
            os.makedirs(save_dir_plots)

        batch_size_train = len(dataset_train) if batch_train == "full" else batch_train
        batch_size_test = len(dataset_test) if batch_test == "full" else batch_test

        train_loader = DataLoader(dataset_train, batch_size=batch_size_train, shuffle=True)
        test_loader = DataLoader(dataset_test, batch_size=batch_size_test, shuffle=False)

        # Best-model tracking (in RAM, no disk I/O needed)
        _best_val_loss = float("inf")
        _best_val_epoch = -1
        _best_unet_state: dict | None = None

        #for each epoches
        for epoch in range(self.stats["epoch"], epochs):
            last_t_mean = 0.0

            #take a training batch
            for batch in train_loader:
                start_time = time.time()
                if len(batch) == 5:
                    x_target, alpha_target, cond, x_init, sample_weight = batch
                    sample_weight = sample_weight.to(device).reshape(-1)
                else:
                    x_target, alpha_target, cond, x_init = batch
                    sample_weight = None
                x_target = x_target.to(device)
                alpha_target = alpha_target.to(device)
                cond = cond.to(device).float()
                x_init = x_init.to(device)
                batch_size = x_target.shape[0]

                # add noise - since noise is random its a DDPM
                t = torch.randint(0, self.sampler.T, (batch_size,), device=device).long()
                last_t_mean = float(t.detach().float().mean().cpu().item())
                x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(x_target, t, device)
                alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(alpha_target, t, device)

                # In epsilon mode the network predicts forward noise. In x0
                # mode it predicts the clean target latent/AoA directly.
                x_pred, alpha_pred = self.unet(x_noisy,alpha_noisy,cond,x_init,t,)
                x_supervision = x_target if self.pred_mode == "x0" else x_noise
                alpha_supervision = alpha_target if self.pred_mode == "x0" else alpha_noise

                # compute loss
                if sample_weight is None:
                    loss_x = self._base_loss(x_pred, x_supervision)
                    loss_aoa = self._base_loss(alpha_pred, alpha_supervision)
                else:
                    weight_norm = torch.clamp(sample_weight.mean(), min=1e-8)
                    loss_x = (self._base_loss_per_sample(x_pred, x_supervision) * sample_weight).mean() / weight_norm
                    loss_aoa = (self._base_loss_per_sample(alpha_pred, alpha_supervision) * sample_weight).mean() / weight_norm
                reg_core = self._compute_reg_term(x_noisy, x_pred, t, x_target, sample_weight=sample_weight)
                reg_loss = self.reg_factor * reg_core
                total_loss = self.weights[0] * loss_x + self.weights[1] * loss_aoa + reg_loss

                self.opt.zero_grad()
                total_loss.backward()
                self.opt.step()

                self.elapsed_time += time.time() - start_time
                self.stats["current_loss"] = total_loss.item()

            self.stats["train_loss"] = np.append(self.stats["train_loss"], self.stats["current_loss"])
            self.stats["train_loss_epoch"] = np.append(self.stats["train_loss_epoch"], epoch)
            self.stats["epoch"] = epoch
            self._step_epoch_scheduler()

            if epoch % stats_intvl == 0:
                self.unet.eval()
                current_lr = self.opt.param_groups[0]["lr"]
                print(
                    f"DDM[{epoch}] train={self.stats['current_loss']:.6f} | "
                    f"dt={self.elapsed_time:.2f}s | t_mean={last_t_mean:.2f} | lr={current_lr:.2e}"
                )

                with torch.no_grad():
                    val_batch = next(iter(test_loader))
                    x_target, alpha_target, cond, x_init = val_batch
                    x_target = x_target.to(device)
                    alpha_target = alpha_target.to(device)
                    cond = cond.to(device).float()
                    x_init = x_init.to(device)
                    batch_size = x_target.shape[0]

                    # add noise
                    t = torch.randint(0, self.sampler.T, (batch_size,), device=device).long()
                    val_t_mean = float(t.detach().float().mean().cpu().item())
                    x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(x_target, t, device)
                    alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(alpha_target, t, device)

                    # predict noise or clean x0 depending on pred_mode
                    x_pred, alpha_pred = self.unet(
                        x_noisy,
                        alpha_noisy,
                        cond,
                        x_init,
                        t,
                    )
                    x_supervision = x_target if self.pred_mode == "x0" else x_noise
                    alpha_supervision = alpha_target if self.pred_mode == "x0" else alpha_noise

                    # compute loss
                    loss_x = self._base_loss(x_pred, x_supervision)
                    loss_aoa = self._base_loss(alpha_pred, alpha_supervision)
                    reg_core = self._compute_reg_term(x_noisy, x_pred, t, x_target)
                    reg_loss = self.reg_factor * reg_core
                    total_loss = self.weights[0] * loss_x + self.weights[1] * loss_aoa + reg_loss

                self.stats["test_loss"] = np.append(self.stats["test_loss"], total_loss.item())
                self.stats["test_loss_x"] = np.append(self.stats["test_loss_x"], loss_x.item())
                self.stats["test_loss_AoA"] = np.append(self.stats["test_loss_AoA"], loss_aoa.item())
                self.stats["test_loss_mean_reg"] = np.append(self.stats["test_loss_mean_reg"], reg_loss.item())
                self.stats["test_loss_epoch"] = np.append(self.stats["test_loss_epoch"], epoch)

                # Track best model by val loss — skip early warmup epochs
                # (early epochs have artificially low noisy val loss from random t-sampling)
                _warmup = int(0.35 * epochs)  # start tracking after 35% of training
                if epoch >= _warmup and total_loss.item() < _best_val_loss:
                    _best_val_loss = total_loss.item()
                    _best_val_epoch = epoch
                    _best_unet_state = {k: v.cpu().clone() for k, v in self.unet.state_dict().items()}

                self.unet.train()
                self._step_plateau_scheduler(total_loss)

                print(
                    f"DDM[{epoch}] val total={total_loss.item():.6f} | "
                    f"x={loss_x.item():.6f} | aoa={loss_aoa.item():.6f} | "
                    f"reg={reg_loss.item():.6f} | t_mean={val_t_mean:.2f}"
                )

            if save and (epoch % save_intvl == 0 or epoch == epochs - 1):
                print(f"Saving model at epoch {epoch}")
                self.save(save_dir, **kwargs)

            self._plot_samples(
                epoch=epoch,
                dataloader_test=test_loader,
                save_plots=save_plots,
                plot_intvl=plot_intvl,
                save_dir_plots=save_dir_plots,
                device=device,
                **kwargs,
            )

        # Restore best model weights after training
        if _best_unet_state is not None:
            _dev = next(self.unet.parameters()).device
            self.unet.load_state_dict({k: v.to(_dev) for k, v in _best_unet_state.items()})
            self.stats["best_val_epoch_restored"] = int(_best_val_epoch)
            self.stats["best_val_loss_restored"] = float(_best_val_loss)
            print(f"Best model restored from epoch {_best_val_epoch} (val_loss={_best_val_loss:.6f})")

    def __call__(self, noise_list, params, encoded_init, output_decoded=False, T=None):
        noise_x, noise_alpha = noise_list
        self.bae_model.to(noise_x.device)

        gen_airfoil, gen_alpha = self.sampler.sample_airfoil(
            self.unet,
            noise_x,
            noise_alpha,
            params,
            encoded_init,
            T=T,
        )

        if output_decoded:
            gen_airfoil = self._denormalize_latent(gen_airfoil)
            gen_airfoil = self.bae_model.decode_z(
                gen_airfoil,
                z_ae_mode=False,
                denormalize_output=True,
                normalized_data=False,
            )[0]
            gen_alpha = denormalize_tensor(gen_alpha, self.aoas_mean_std)

        return gen_airfoil, gen_alpha
