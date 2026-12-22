from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .config import Config
from .utils import pick_device, set_seed
from .dataset import load_raw_splits, build_trajectory_pairs, encode_airfoils
from .train import add_gradient_condition, load_ae
from .metrics import save_json
from .unet import SinusoidalTimeEmbedding

def _raw_features(pairs):
    z_current = np.asarray(pairs["z_current"], dtype=np.float32).reshape(len(pairs["alpha_np"]), -1)
    grad = np.asarray(pairs["grad_z"], dtype=np.float32).reshape(len(pairs["alpha_np"]), -1)
    c = np.asarray(pairs["conditions_np"], dtype=np.float32).reshape(len(pairs["alpha_np"]), -1)
    a_current = np.asarray(pairs["alpha_current_np"], dtype=np.float32).reshape(len(pairs["alpha_np"]), 1)
    progress = np.asarray(pairs.get("progress_np", np.zeros((len(pairs["alpha_np"]), 1), dtype=np.float32)),
                          dtype=np.float32).reshape(len(pairs["alpha_np"]), 1)
    a_next = np.asarray(pairs["alpha_np"], dtype=np.float32).reshape(-1)
    X = np.concatenate([z_current, grad, c, a_current, progress], axis=1).astype(np.float32)
    y = (a_next - a_current.reshape(-1)).astype(np.float32)
    return X, y

def _aoa_metrics_from_pred(pred, y):
    err = pred - y
    return {
        "aoa_mae": float(np.mean(np.abs(err))),
        "aoa_rmse": float(np.sqrt(np.mean(err ** 2))),
        "aoa_bias": float(np.mean(err)),
        "aoa_true_mean": float(np.mean(y)), "aoa_true_std": float(np.std(y)),
        "aoa_pred_mean": float(np.mean(pred)), "aoa_pred_std": float(np.std(pred)),
        "aoa_corr": float(np.corrcoef(pred, y)[0, 1]) if len(y) > 1 else float("nan"),
        "n_test_pairs": int(len(y)),
    }

def _eval_aoa(pred_delta, pairs):
    _, y_delta = _raw_features(pairs)
    one = _aoa_metrics_from_pred(pred_delta, y_delta)

    case = np.asarray(pairs["case_nums_np"])
    slc = np.asarray(pairs["slice_curr_np"])
    a_current = np.asarray(pairs["alpha_current_np"], dtype=np.float64).reshape(-1)
    a_next = np.asarray(pairs["alpha_np"], dtype=np.float64).reshape(-1)
    pred_final = []
    true_final = []
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]
        idx = idx[np.argsort(slc[idx])]
        if idx.size == 0:
            continue
        first = int(idx[0])
        last = int(idx[-1])
        pred_final.append(float(a_current[first] + np.sum(pred_delta[idx])))
        true_final.append(float(a_next[last]))

    out = _aoa_metrics_from_pred(np.asarray(pred_final, dtype=np.float32),
                                 np.asarray(true_final, dtype=np.float32))
    out["aoa_n_cases"] = int(out.pop("n_test_pairs"))
    out["aoa_one_step_mae"] = one["aoa_mae"]
    out["aoa_one_step_rmse"] = one["aoa_rmse"]
    out["aoa_one_step_bias"] = one["aoa_bias"]
    out["aoa_one_step_corr"] = one["aoa_corr"]
    out["aoa_n_pairs"] = int(one["n_test_pairs"])
    out["aoa_basis"] = (
        "PRIMARY aoa_* = FINAL AoA after per-case rollout accumulation. "
        "The AoA head is a separate conditional scalar DDPM trained on 5-step "
        "trajectory pairs: [z_current, grad_z, conditions, alpha_current, progress] "
        "-> delta_alpha = alpha_next - alpha_current."
    )
    return out

class AoADiffusionHead(nn.Module):
    def __init__(self, feat_dim, hidden=256, time_dim=32):
        super().__init__()
        self.time = SinusoidalTimeEmbedding(time_dim)
        self.net = nn.Sequential(nn.Linear(feat_dim + 1 + time_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, feat, x_t, t):
        te = self.time(t)
        return self.net(torch.cat([feat, x_t.view(-1, 1), te], dim=1)).squeeze(-1)

class _ScalarDDPM:
    def __init__(self, T=100, device="cpu"):
        self.T = int(T)
        self.betas = torch.linspace(1e-4, 2e-2, self.T, device=device)
        self.abar = torch.cumprod(1.0 - self.betas, 0)

    def loss(self, model, feat, x0):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        ab = self.abar[t]
        noise = torch.randn_like(x0)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
        return ((model(feat, x_t, t) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, feat, num_steps=20):
        b = feat.shape[0]
        x = torch.randn(b, device=feat.device)
        seq = torch.linspace(self.T - 1, 0, int(num_steps) + 1).round().long()
        for i in range(int(num_steps)):
            t, tp = int(seq[i]), int(seq[i + 1])
            tt = torch.full((b,), t, device=feat.device, dtype=torch.long)
            eps = model(feat, x, tt)
            ab, abp = self.abar[t], self.abar[tp]
            x0 = (x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)
            x = torch.sqrt(abp) * x0 + torch.sqrt(torch.clamp(1.0 - abp, min=0.0)) * eps
        return x

def train_aoa_head(train_pairs, val_pairs, test_pairs, device, mode="diffusion",
                   epochs=3000, lr=1e-3, hidden=256, batch_size=512, patience=400,
                   T=100, n_avg=8, ddim_steps=20, seed=42, verbose=True):
    if mode != "diffusion":
        raise ValueError("AoA head only supports mode='diffusion'.")
    set_seed(seed)
    Xtr, ytr = _raw_features(train_pairs)
    Xva, yva = _raw_features(val_pairs)
    Xte, yte = _raw_features(test_pairs)
    st = {"x_mean": Xtr.mean(0), "x_std": Xtr.std(0) + 1e-6,
          "y_mean": float(ytr.mean()), "y_std": float(ytr.std() + 1e-6), "mode": "diffusion"}

    # Standardize features and targets to zero mean, unit variance
    def to_t(X, y):
        return (torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device),
                torch.tensor((y - st["y_mean"]) / st["y_std"], dtype=torch.float32, device=device))
    Xtr_t, ytr_t = to_t(Xtr, ytr); Xva_t, yva_t = to_t(Xva, yva); Xte_t, _ = to_t(Xte, yte)


    net = AoADiffusionHead(Xtr.shape[1], hidden, 32).to(device)
    ddpm = _ScalarDDPM(T, device)
    def loss_on(Xb, yb):
        return ddpm.loss(net, Xb, yb)

    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    n = Xtr_t.shape[0]
    if verbose:
        print(f"[aoa-{mode}] in_dim={Xtr.shape[1]} train={n} val={Xva_t.shape[0]} test={Xte_t.shape[0]} "
              f"| delta_alpha mean={st['y_mean']:.3f} std={st['y_std']:.3f} deg")
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        net.train(); perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            l = loss_on(Xtr_t[idx], ytr_t[idx])
            opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_on(Xva_t, yva_t))
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: vv.detach().clone() for k, vv in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose: print(f"[aoa-{mode}] early stop @ {ep} (best_val={best:.4f})")
                break
        if verbose and ep % 200 == 0:
            print(f"[aoa-{mode}] epoch {ep}: val={v:.4f}")
    if best_state is not None:
        net.load_state_dict(best_state)

    net.eval()
    with torch.no_grad():
        acc = None
        for _ in range(max(1, int(n_avg))):
            s = ddpm.sample(net, Xte_t, num_steps=ddim_steps).cpu().numpy()
            acc = s if acc is None else acc + s
        pn = acc / max(1, int(n_avg))
    pred = pn * st["y_std"] + st["y_mean"]
    metrics = _eval_aoa(pred, test_pairs)
    metrics["mode"] = "diffusion"
    metrics["target"] = "5-step delta_alpha = alpha_next - alpha_current; final AoA from rollout accumulation"
    metrics["note"] = (
        "decoupled AoA head (separate network); pair features are z_current + grad_z + "
        "conditions + alpha_current + progress; geometry model unchanged."
    )
    ckpt = {"state_dict": net.state_dict(), "stats": st, "in_dim": int(Xtr.shape[1]),
            "hidden": int(hidden), "mode": "diffusion", "T": int(T), "ddim_steps": int(ddim_steps),
            "n_avg": int(n_avg), "feature_set": "z_current_grad_conditions_alpha_current_progress",
            "target": "delta_alpha_5step"}
    return ckpt, metrics

def load_aoa_head(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    mode = ck.get("mode", "diffusion")
    if mode != "diffusion":
        raise ValueError(f"Unsupported AoA head mode in checkpoint: {mode!r}")
    net = AoADiffusionHead(int(ck["in_dim"]), int(ck["hidden"]), 32).to(device)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return {"net": net, "mode": "diffusion", "ddpm": _ScalarDDPM(int(ck.get("T", 100)), device), "ck": ck}, ck["stats"]

@torch.no_grad()
def aoa_metrics_for_pairs(head, st, pairs, device):
    X, y = _raw_features(pairs)
    if X.shape[1] != len(st["x_mean"]):
        raise ValueError(
            f"AoA head feature dimension mismatch: checkpoint expects {len(st['x_mean'])}, "
            f"current code produced {X.shape[1]}. Retrain aoa_head.pt with the current "
            "z_current + grad_z + conditions + alpha_current + progress feature set."
        )
    Xn = torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device)
    ck = head["ck"]; acc = None
    for _ in range(max(1, int(ck.get("n_avg", 8)))):
        s = head["ddpm"].sample(head["net"], Xn, num_steps=int(ck.get("ddim_steps", 20))).cpu().numpy()
        acc = s if acc is None else acc + s
    pn = acc / max(1, int(ck.get("n_avg", 8)))
    pred = pn * st["y_std"] + st["y_mean"]
    return _eval_aoa(pred, pairs)

def _prepare(df, airfoils, ae, cfg, device):
    pairs = build_trajectory_pairs(df, airfoils, step=cfg.step)
    pairs["z_current"] = encode_airfoils(ae, pairs["current_airfoils_np"], device,
                                         cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["z_next"] = encode_airfoils(ae, pairs["next_airfoils_np"], device,
                                      cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["z_initial"] = encode_airfoils(ae, pairs["initial_airfoils_np"], device,
                                         cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs = add_gradient_condition(pairs, ae, cfg, device)
    return pairs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ae_checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", default="outputs/aoa_head")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = pick_device(args.device)
    cfg = Config(ae_checkpoint=args.ae_checkpoint, data_dir=args.data_dir, step=int(args.step), device=str(device))
    ae = load_ae(cfg, device)
    (df_tr, af_tr), (df_va, af_va), (df_te, af_te) = load_raw_splits(cfg.data_dir)
    tr = _prepare(df_tr, af_tr, ae, cfg, device)
    va = _prepare(df_va, af_va, ae, cfg, device)
    te = _prepare(df_te, af_te, ae, cfg, device)
    ckpt, metrics = train_aoa_head(tr, va, te, device, mode="diffusion", epochs=args.epochs)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out / "aoa_head.pt")
    save_json(metrics, out / "aoa_metrics.json")
    print(f"[aoa] diffusion delta-AoA rollout over {metrics['aoa_n_cases']} test cases: "
          f"mae={metrics['aoa_mae']:.3f} rmse={metrics['aoa_rmse']:.3f} bias={metrics['aoa_bias']:+.3f} "
          f"corr={metrics['aoa_corr']:.3f} one-step_mae={metrics['aoa_one_step_mae']:.3f}")
    print(f"[aoa] saved -> {out}")

if __name__ == "__main__":
    main()
