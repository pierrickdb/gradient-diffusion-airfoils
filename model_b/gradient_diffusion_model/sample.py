from __future__ import annotations
import argparse
import pickle
import numpy as np
import torch

from .config import Config, config_from_checkpoint_dict
from .utils import pick_device
from .bezier_autoencoder import BezierAutoencoder
from .dataset import load_raw_splits, build_trajectory_pairs, encode_airfoils, GradientTrajectoryDataset
from .unet import SimpleGradientUNet1D
from .diffusion import DDPM

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", type=str, default=Config.data_dir)
    p.add_argument("--ae_checkpoint", type=str, default=None)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--num", type=int, default=16)
    p.add_argument("--out_npz", type=str, default="samples_gradient_ddpm.npz")
    p.add_argument("--device", type=str, default=Config.device)
    args = p.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config", {})
    cfg = config_from_checkpoint_dict(cfg_dict)
    cfg.data_dir = args.data_dir
    cfg.ae_checkpoint = args.ae_checkpoint or cfg.ae_checkpoint
    cfg.device = args.device

    from .train import add_gradient_condition, load_ae
    ae = load_ae(cfg, device)
    ae.eval()

    splits = load_raw_splits(cfg.data_dir)
    split_map = {"train": splits[0], "val": splits[1], "test": splits[2]}
    df, af = split_map[args.split]
    pairs = build_trajectory_pairs(df, af, step=cfg.step)
    n = min(args.num, len(pairs["current_airfoils_np"]))
    for k in list(pairs.keys()):
        if isinstance(pairs[k], np.ndarray):
            pairs[k] = pairs[k][:n]
    pairs["z_current"] = encode_airfoils(ae, pairs["current_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["z_initial"] = encode_airfoils(ae, pairs["initial_airfoils_np"], device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["z_next"] = pairs["z_current"].copy()
    pairs = add_gradient_condition(pairs, ae, cfg, device)

    stats = ckpt["stats"]
    ds = GradientTrajectoryDataset(pairs, stats=stats, use_progress_condition=cfg.use_progress_condition)
    batch = {k: torch.stack([ds[i][k] for i in range(n)]).to(device)
             for k in ["grad", "c", "alpha", "z_current", "z_initial", "z_from_initial"]}

    z_channels, n_points = ckpt["z_shape"]
    net = SimpleGradientUNet1D(
        z_channels,
        n_points,
        cfg.cond_dim,
        cfg.alpha_dim,
        cfg.base_channels,
        cfg.time_dim,
        self_condition=getattr(cfg, "self_condition", False),
        use_z_initial_condition=getattr(cfg, "use_z_initial_condition", False),
        use_z_from_initial_condition=getattr(cfg, "use_z_from_initial_condition", False),
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    ddpm = DDPM(cfg.timesteps, cfg.beta_start, cfg.beta_end, device=device,
                prediction_type=cfg.prediction_type,
                self_condition=getattr(cfg, "self_condition", False),
                self_condition_prob=getattr(cfg, "self_condition_prob", 0.5))

    delta_norm = ddpm.sample(
        net,
        (n, z_channels, n_points),
        batch["grad"],
        batch["z_current"],
        batch["c"],
        batch["alpha"],
        z_initial=batch["z_initial"],
        z_from_initial=batch["z_from_initial"],
    )
    d_mean = torch.tensor(stats["d_mean"], device=device)
    d_std = torch.tensor(stats["d_std"], device=device)
    delta = delta_norm * d_std + d_mean
    z_next_pred = batch["z_current"] + delta
    airfoil_pred, _, _ = ae.decode_z(z_next_pred, z_ae_mode=cfg.z_ae_mode, normalized_data=cfg.normalize_z)

    np.savez(args.out_npz, z_next_pred=z_next_pred.cpu().numpy(), airfoil_pred=airfoil_pred.cpu().numpy())
    print(f"saved {args.out_npz}")

if __name__ == "__main__":
    main()
