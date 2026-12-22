from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


def _aoa_metrics_from_pred(pred, y):
    err = pred - y
    return {
        "aoa_mae": float(np.mean(np.abs(err))),
        "aoa_rmse": float(np.sqrt(np.mean(err ** 2))),
        "aoa_bias": float(np.mean(err)),
        "aoa_true_mean": float(np.mean(y)),
        "aoa_true_std": float(np.std(y)),
        "aoa_pred_mean": float(np.mean(pred)),
        "aoa_pred_std": float(np.std(pred)),
        "aoa_corr": float(np.corrcoef(pred, y)[0, 1]) if len(y) > 1 else float("nan"),
        "n_test_pairs": int(len(y)),
    }


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb


class AoADiffusionHead(nn.Module):
    def __init__(self, feat_dim: int, hidden: int = 256, time_dim: int = 32):
        super().__init__()
        self.time = SinusoidalTimeEmbedding(time_dim)
        self.net = nn.Sequential(
            nn.Linear(feat_dim + 1 + time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feat, x_t, t):
        return self.net(torch.cat([feat, x_t.view(-1, 1), self.time(t)], dim=1)).squeeze(-1)


class ScalarDDPM:
    def __init__(self, T: int = 100, device="cpu"):
        self.T = int(T)
        self.device = torch.device(device)
        self.betas = torch.linspace(1e-4, 2e-2, self.T, device=self.device)
        self.abar = torch.cumprod(1.0 - self.betas, 0)

    #add noise
    def loss(self, model, feat, x0):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        ab = self.abar[t]
        noise = torch.randn_like(x0)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
        return ((model(feat, x_t, t) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, feat, num_steps: int = 20):
        b = feat.shape[0]
        x = torch.randn(b, device=feat.device)
        seq = torch.linspace(self.T - 1, 0, int(num_steps) + 1).round().long().to(feat.device)
        for i in range(int(num_steps)):
            t, t_prev = int(seq[i].item()), int(seq[i + 1].item())
            tt = torch.full((b,), t, device=feat.device, dtype=torch.long)
            eps = model(feat, x, tt)
            ab, ab_prev = self.abar[t], self.abar[t_prev]
            x0 = (x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(torch.clamp(ab, min=1e-8))
            x = torch.sqrt(ab_prev) * x0 + torch.sqrt(torch.clamp(1.0 - ab_prev, min=0.0)) * eps
        return x


def build_features(z_init, c, alpha_init):
    z = np.asarray(z_init, dtype=np.float32).reshape(len(z_init), -1)
    c = np.asarray(c, dtype=np.float32)
    a = np.asarray(alpha_init, dtype=np.float32).reshape(len(z_init), 1)
    return np.concatenate([z, c, a], axis=1).astype(np.float32)

#same architecture size as in gradient diffusion model step 5
def train_aoa_head(
    z_train,
    c_train,
    alpha_init_train,
    alpha_final_train,
    z_val,
    c_val,
    alpha_init_val,
    alpha_final_val,
    z_test,
    c_test,
    alpha_init_test,
    alpha_final_test,
    device,
    epochs: int = 3000,
    lr: float = 1e-3,
    hidden: int = 256,
    batch_size: int = 512,
    patience: int = 400,
    T: int = 100,
    n_avg: int = 8,
    ddim_steps: int = 20,
    seed: int = 42,
):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    Xtr = build_features(z_train, c_train, alpha_init_train)
    Xva = build_features(z_val, c_val, alpha_init_val)
    Xte = build_features(z_test, c_test, alpha_init_test)
    ytr = np.asarray(alpha_final_train, dtype=np.float32).reshape(-1)
    yva = np.asarray(alpha_final_val, dtype=np.float32).reshape(-1)
    yte = np.asarray(alpha_final_test, dtype=np.float32).reshape(-1)
    st = {
        "x_mean": Xtr.mean(0),
        "x_std": Xtr.std(0) + 1e-6,
        "y_mean": float(ytr.mean()),
        "y_std": float(ytr.std() + 1e-6),
    }

    def to_t(X, y):
        return (
            torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device),
            torch.tensor((y - st["y_mean"]) / st["y_std"], dtype=torch.float32, device=device),
        )

    Xtr_t, ytr_t = to_t(Xtr, ytr)
    Xva_t, yva_t = to_t(Xva, yva)
    Xte_t, _ = to_t(Xte, yte)
    net = AoADiffusionHead(Xtr.shape[1], hidden=hidden).to(device)
    ddpm = ScalarDDPM(T=T, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    best, best_state, bad = float("inf"), None, 0
    n = Xtr_t.shape[0]
    print(f"[aoa-head] train={n} val={Xva_t.shape[0]} test={Xte_t.shape[0]} "
          f"| alpha_final mean={st['y_mean']:.3f} std={st['y_std']:.3f} deg")
    for ep in range(1, int(epochs) + 1):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, int(batch_size)):
            idx = perm[i:i + int(batch_size)]
            loss = ddpm.loss(net, Xtr_t[idx], ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(ddpm.loss(net, Xva_t, yva_t))
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(patience):
                print(f"[aoa-head] early stop @ {ep} best_val={best:.4f}")
                break
        if ep % 200 == 0:
            print(f"[aoa-head] epoch {ep}: val={val:.4f}")
    if best_state is not None:
        net.load_state_dict(best_state)

    true_final = np.asarray(alpha_final_test, dtype=np.float32).reshape(-1)
    pred_final = predict_final(net, ddpm, st, Xte, device, n_avg=n_avg, ddim_steps=ddim_steps)
    metrics = {}
    final_metrics = _aoa_metrics_from_pred(pred_final, true_final)
    final_metrics = {f"final_{k}": v for k, v in final_metrics.items()}
    metrics.update(final_metrics)
    metrics["target"] = "alpha_final; conditional scalar DDPM samples final AoA directly from pure noise"
    ckpt = {
        "state_dict": net.state_dict(),
        "stats": st,
        "in_dim": int(Xtr.shape[1]),
        "hidden": int(hidden),
        "T": int(T),
        "n_avg": int(n_avg),
        "ddim_steps": int(ddim_steps),
        "feature_set": "z_init_conditions_alpha_init",
        "target": "alpha_final",
        "metrics": metrics,
        "test_pred_final": pred_final.astype(np.float32),
        "test_true_final": true_final.astype(np.float32),
    }
    return ckpt, metrics


@torch.no_grad()
def predict_final(net, ddpm, st, X, device, n_avg: int = 8, ddim_steps: int = 20):
    Xn = torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device)
    acc = None
    for _ in range(max(1, int(n_avg))):
        s = ddpm.sample(net, Xn, num_steps=int(ddim_steps)).cpu().numpy()
        acc = s if acc is None else acc + s
    pred_norm = acc / max(1, int(n_avg))
    return pred_norm * st["y_std"] + st["y_mean"]
