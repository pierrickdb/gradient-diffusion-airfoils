from __future__ import annotations
import torch
import torch.nn.functional as F

class DDPM:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=2e-2, device="cpu",
                 phase_weights=None, prediction_type="epsilon",
                 delta_mean=None, delta_std=None,
                 grad_mean=None, grad_std=None,
                 direction_loss_weight=0.0, log_mag_loss_weight=0.0,
                 direction_loss_progress_max=None, direction_loss_delta_waviness_positive_only=False,
                 direction_vector_loss_weight=0.0, direction_vector_loss_progress_max=None,
                 self_condition=False, self_condition_prob=0.5,
                 waviness_weight_power=0.0, waviness_median=None, waviness_clip=(1.0, 6.0),
                 delta_l2_weight_power=0.0, delta_l2_median=None,
                 delta_l2_weight_progress_max=None, delta_l2_weight_clip=(1.0, 6.0),
                 state_aug_prob=0.0, state_aug_std=0.0, state_aug_progress_max=None):
        self.timesteps = int(timesteps)
        self.device = torch.device(device)
        self.betas = torch.linspace(beta_start, beta_end, self.timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.prediction_type = str(prediction_type)

        if phase_weights is None or all(abs(w - 1.0) < 1e-9 for w in phase_weights):
            self.phase_weights = None
        else:
            self.phase_weights = torch.tensor(list(phase_weights), dtype=torch.float32,
                                              device=self.device)

        self.delta_mean = (torch.as_tensor(delta_mean, dtype=torch.float32, device=self.device)
                           if delta_mean is not None else None)
        self.delta_std = (torch.as_tensor(delta_std, dtype=torch.float32, device=self.device)
                          if delta_std is not None else None)
        self.grad_mean = (torch.as_tensor(grad_mean, dtype=torch.float32, device=self.device)
                          if grad_mean is not None else None)
        self.grad_std = (torch.as_tensor(grad_std, dtype=torch.float32, device=self.device)
                         if grad_std is not None else None)
        self.direction_loss_weight = float(direction_loss_weight)
        self.direction_loss_progress_max = (float(direction_loss_progress_max)
                                            if direction_loss_progress_max is not None else None)
        self.direction_loss_delta_waviness_positive_only = bool(direction_loss_delta_waviness_positive_only)
        self.direction_vector_loss_weight = float(direction_vector_loss_weight)
        self.direction_vector_loss_progress_max = (float(direction_vector_loss_progress_max)
                                                  if direction_vector_loss_progress_max is not None else None)
        self.log_mag_loss_weight = float(log_mag_loss_weight)
        self.self_condition = bool(self_condition)
        self.self_condition_prob = float(self_condition_prob)
        self.waviness_weight_power = float(waviness_weight_power)
        self.waviness_median = float(waviness_median) if waviness_median else None
        self.waviness_clip = tuple(waviness_clip)
        self.delta_l2_weight_power = float(delta_l2_weight_power)
        self.delta_l2_median = float(delta_l2_median) if delta_l2_median else None
        self.delta_l2_weight_progress_max = (float(delta_l2_weight_progress_max)
                                             if delta_l2_weight_progress_max is not None else None)
        self.delta_l2_weight_clip = tuple(delta_l2_weight_clip)
        self.state_aug_prob = float(state_aug_prob)
        self.state_aug_std = float(state_aug_std)
        self.state_aug_progress_max = (float(state_aug_progress_max)
                                       if state_aug_progress_max is not None else None)

    def _phase_weight(self, progress: torch.Tensor) -> torch.Tensor:
        p = progress.reshape(-1).clamp(0.0, 1.0 - 1e-6)
        n = self.phase_weights.shape[0]
        idx = (p * n).long().clamp(0, n - 1)
        return self.phase_weights[idx]

    def _sample_weight(self, batch):
        w = None
        if self.phase_weights is not None and "progress" in batch:
            w = self._phase_weight(batch["progress"])
        if self.waviness_weight_power > 0.0 and self.waviness_median and "waviness" in batch:
            wav = batch["waviness"].reshape(-1)
            ww = torch.clamp((wav / self.waviness_median) ** self.waviness_weight_power,
                             self.waviness_clip[0], self.waviness_clip[1])
            w = ww if w is None else w * ww
        if self.delta_l2_weight_power > 0.0 and self.delta_l2_median:
            delta = batch["delta"]
            if self.delta_mean is not None and self.delta_std is not None:
                delta = delta * self.delta_std + self.delta_mean
            dl2 = delta.flatten(1).norm(dim=1)
            dw = torch.clamp((dl2 / self.delta_l2_median) ** self.delta_l2_weight_power,
                             self.delta_l2_weight_clip[0], self.delta_l2_weight_clip[1])
            if self.delta_l2_weight_progress_max is not None and "progress" in batch:
                early = (batch["progress"].reshape(-1) <= self.delta_l2_weight_progress_max)
                dw = torch.where(early, dw, torch.ones_like(dw))
            w = dw if w is None else w * dw
        return w

    def _direction_weight(self, batch, base_w):
        w = base_w
        if self.direction_loss_progress_max is not None and "progress" in batch:
            mask = (batch["progress"].reshape(-1) <= self.direction_loss_progress_max).float()
            w = mask if w is None else w * mask
        if self.direction_loss_delta_waviness_positive_only and "delta_waviness" in batch:
            mask = (batch["delta_waviness"].reshape(-1) > 0.0).float()
            w = mask if w is None else w * mask
        return w

    def _direction_vector_weight(self, batch, base_w):
        w = base_w
        if self.direction_vector_loss_progress_max is not None and "progress" in batch:
            mask = (batch["progress"].reshape(-1) <= self.direction_vector_loss_progress_max).float()
            w = mask if w is None else w * mask
        return w
    
    #takes delta and t and returns x_t and noise
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(x0)
        a_bar = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise, noise

    def _augment_state(self, batch, x0):
        if (self.state_aug_prob <= 0.0 or self.state_aug_std <= 0.0
                or self.delta_mean is None or self.delta_std is None):
            return x0, batch["z_current"], batch["grad"]

        b = x0.shape[0]
        mask = torch.rand(b, device=x0.device) < self.state_aug_prob
        if self.state_aug_progress_max is not None and "progress" in batch:
            mask = mask & (batch["progress"].reshape(-1) <= self.state_aug_progress_max)
        if not bool(mask.any()):
            return x0, batch["z_current"], batch["grad"]

        raw_delta = x0 * self.delta_std + self.delta_mean
        delta_l2 = raw_delta.flatten(1).norm(dim=1).clamp_min(1e-8)
        noise = torch.randn_like(raw_delta)
        noise = noise / noise.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1)
        noise = noise * (self.state_aug_std * delta_l2).view(-1, 1, 1)
        noise = torch.where(mask.view(-1, 1, 1), noise, torch.zeros_like(noise))

        z_current = batch["z_current"] + noise
        x0_aug_raw = raw_delta - noise
        x0_aug = (x0_aug_raw - self.delta_mean) / self.delta_std

        grad = batch["grad"]
        if self.grad_mean is not None and self.grad_std is not None:
            grad_raw = grad * self.grad_std + self.grad_mean
            grad = (grad_raw + noise - self.grad_mean) / self.grad_std
        return x0_aug, z_current, grad

    def _x0_from_out(self, out, x_t, a_bar):
        if self.prediction_type == "x0":
            return out
        return (x_t - torch.sqrt(1.0 - a_bar) * out) / torch.sqrt(torch.clamp(a_bar, min=1e-8))

    def _eps_from_out(self, out, x_t, a_bar):
        if self.prediction_type == "x0":
            return (x_t - torch.sqrt(a_bar) * out) / torch.sqrt(torch.clamp(1.0 - a_bar, min=1e-8))
        return out

    def _model(self, model, x_t, grad, z_current, c, alpha, t, self_cond=None,
               z_initial=None, z_from_initial=None):
        return model(
            x_t,
            grad,
            z_current,
            c,
            alpha,
            t,
            self_cond=self_cond,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )

    def _self_condition_input(self, model, x_t, grad, z_current, c, alpha, t,
                              z_initial=None, z_from_initial=None):
        if not self.self_condition:
            return None
        if model.training and torch.rand((), device=x_t.device).item() > self.self_condition_prob:
            return torch.zeros_like(x_t)
        with torch.no_grad():
            out0 = self._model(
                model,
                x_t,
                grad,
                z_current,
                c,
                alpha,
                t,
                self_cond=torch.zeros_like(x_t),
                z_initial=z_initial,
                z_from_initial=z_from_initial,
            )
            a_bar = self.alpha_bars[t].view(-1, 1, 1)
            return self._x0_from_out(out0, x_t, a_bar).detach()

    #get unet and 32 pairs
    def loss(self, model, batch):
        x0 = batch["delta"] #delta
        x0, z_current, grad = self._augment_state(batch, x0) #get delta, z_current, grad
        b = x0.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x0.device).long() #randomly sample t
        x_t, noise = self.q_sample(x0, t) #DDPM: creates x_t by directly adding noise at t using the formula torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise
        
        #conditioning input for unet
        z_initial = batch.get("z_initial")
        z_from_initial = batch.get("z_from_initial")
        self_cond = self._self_condition_input(
            model,
            x_t,
            grad,
            z_current,
            batch["c"],
            batch["alpha"],
            t,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )
        #predict delta by passing through the unet model
        out = self._model(
            model,
            x_t,
            grad,
            z_current,
            batch["c"],
            batch["alpha"],
            t,
            self_cond=self_cond,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )

        #predict delta z instead of noise
        target = x0 if self.prediction_type == "x0" else noise

        #calculate the loss
        per_sample = ((out - target) ** 2).flatten(1).mean(dim=1)
        w = self._sample_weight(batch)
        total = self._reduce(per_sample, w)

        if (self.direction_loss_weight > 0.0
                or self.direction_vector_loss_weight > 0.0
                or self.log_mag_loss_weight > 0.0)\
                and self.delta_mean is not None and self.delta_std is not None:
            a_bar = self.alpha_bars[t].view(-1, 1, 1)
            x0_pred = self._x0_from_out(out, x_t, a_bar)
            pr = (x0_pred * self.delta_std + self.delta_mean).flatten(1)
            tr = (x0 * self.delta_std + self.delta_mean).flatten(1)
            if self.direction_loss_weight > 0.0:
                d_per = 1.0 - F.cosine_similarity(pr, tr, dim=1, eps=1e-8)
                total = total + self.direction_loss_weight * self._reduce(d_per, self._direction_weight(batch, w))
            if self.direction_vector_loss_weight > 0.0:
                pr_unit = F.normalize(pr, dim=1, eps=1e-8)
                tr_unit = F.normalize(tr, dim=1, eps=1e-8)
                dv = ((pr_unit - tr_unit) ** 2).mean(dim=1)
                total = total + self.direction_vector_loss_weight * self._reduce(
                    dv, self._direction_vector_weight(batch, w)
                )
            if self.log_mag_loss_weight > 0.0:
                lm = (torch.log((pr.norm(dim=1) + 1e-6) / (tr.norm(dim=1) + 1e-6)).clamp(-5.0, 5.0)) ** 2
                total = total + self.log_mag_loss_weight * self._reduce(lm, w)
        return total

    @staticmethod
    def _reduce(per_sample, w):
        if w is None:
            return per_sample.mean()
        return (w * per_sample).sum() / torch.clamp(w.sum(), min=1e-8)

    @torch.no_grad()
    def sample(self, model, shape, grad, z_current, c, alpha, z_initial=None, z_from_initial=None):
        x = torch.randn(shape, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            self_cond = self._self_condition_input(
                model, x, grad, z_current, c, alpha, t,
                z_initial=z_initial, z_from_initial=z_from_initial
            )
            out = self._model(
                model, x, grad, z_current, c, alpha, t,
                self_cond=self_cond, z_initial=z_initial, z_from_initial=z_from_initial
            )
            beta = self.betas[i]
            alpha_i = self.alphas[i]
            alpha_bar = self.alpha_bars[i]
            eps = self._eps_from_out(out, x, alpha_bar)
            x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
            if i > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)
        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, grad, z_current, c, alpha, num_steps=5, eta=0.0,
                    z_initial=None, z_from_initial=None):
        x = torch.randn(shape, device=self.device) #start from pure noise
        seq = torch.linspace(self.timesteps - 1, 0, int(num_steps) + 1).round().long().to(self.device)
        #5steps: 999, 799, 599, 400, 200, 0
        for i in range(int(num_steps)):
            t = int(seq[i].item()) #799
            t_prev = int(seq[i + 1].item())#599
            tt = torch.full((shape[0],), t, device=self.device, dtype=torch.long)
            self_cond = self._self_condition_input(
                model, x, grad, z_current, c, alpha, tt,
                z_initial=z_initial, z_from_initial=z_from_initial
            )
            out = self._model(model, x, grad, z_current, c, alpha, tt,self_cond=self_cond, z_initial=z_initial, z_from_initial=z_from_initial)#predict delta z at t
            a_bar = self.alpha_bars[t]
            a_bar_prev = self.alpha_bars[t_prev]
            x0 = self._x0_from_out(out, x, a_bar)#delta z clean
            eps = self._eps_from_out(out, x, a_bar)#calculate the noise level
            if eta > 0.0 and t_prev > 0:
                sigma = eta * torch.sqrt((1.0 - a_bar_prev) / (1.0 - a_bar) * (1.0 - a_bar / a_bar_prev))
                x = (torch.sqrt(a_bar_prev) * x0
                     + torch.sqrt(torch.clamp(1.0 - a_bar_prev - sigma ** 2, min=0.0)) * eps
                     + sigma * torch.randn_like(x))
            else:
                x = torch.sqrt(a_bar_prev) * x0 + torch.sqrt(torch.clamp(1.0 - a_bar_prev, min=0.0)) * eps
        return x #return final predicted delta
