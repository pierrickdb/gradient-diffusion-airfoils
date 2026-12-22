from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .utils import pick_device
from .diag_analyse import load_from_checkpoint
from .metrics import (save_json, test_evaluation_delta, evaluate_generation_delta,
                      safe_ae_floor, readabilify, attach_rollout_metrics)
from .plotting import (
    plot_ae_reconstructions, plot_true_vs_generated,
    plot_chain_comparison, plot_chainplot_inference,
)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="best.pt / last.pt from a training run")
    p.add_argument("--data_dir", default=None, help="override data dir (default: from checkpoint config)")
    p.add_argument("--out", default=None, help="output dir (default: <checkpoint_dir>/eval)")
    p.add_argument("--max_samples", type=int, default=None, help="cap generation-metric samples")
    p.add_argument("--avg_mode", choices=["mean", "magpreserve"], default=None,
                   help="how to combine eval_n_avg samples (magpreserve restores wavy amplitude)")
    p.add_argument("--aoa_head", default=None,
                   help="path to a trained decoupled AoA head (aoa_head.pt) -> fills the AoA metrics")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    if args.avg_mode is not None:
        cfg.eval_avg_mode = args.avg_mode
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[eval] checkpoint={args.checkpoint}  device={device}  out={out}  test_pairs={len(test_ds)}")

    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    test_metrics = test_evaluation_delta(net, ddpm, test_loader, device=device)
    max_gen = args.max_samples if args.max_samples is not None else cfg.max_generation_metric_samples
    gen_metrics, airfoil_df = evaluate_generation_delta(
        unet=net, sampler=ddpm, ae=ae, ds=test_ds, pairs=test_pairs, stats=stats, cfg=cfg,
        device=device, max_samples=max_gen, seed=cfg.seed,
    )

    if args.aoa_head:
        try:
            from .aoa import load_aoa_head, aoa_metrics_for_pairs
            anet, ast = load_aoa_head(args.aoa_head, device)
            am = aoa_metrics_for_pairs(anet, ast, test_pairs, device)
            for k in ("aoa_mae", "aoa_rmse", "aoa_bias", "aoa_true_mean", "aoa_true_std",
                      "aoa_pred_mean", "aoa_pred_std", "aoa_corr", "aoa_n_cases",
                      "aoa_one_step_mae", "aoa_one_step_rmse", "aoa_one_step_bias",
                      "aoa_one_step_corr", "aoa_n_pairs", "aoa_basis"):
                if k in am:
                    gen_metrics[k] = am[k]
            gen_metrics["aoa_mode"] = anet.get("mode", "diffusion")
            gen_metrics["aoa_note"] = am.get("aoa_basis", "decoupled AoA head; geometry unchanged.")
            print(f"[eval] AoA head: one-step delta mae={am.get('aoa_one_step_mae', float('nan')):.3f} "
                  f"-> rollout FINAL AoA over {am.get('aoa_n_cases')} cases mae={am['aoa_mae']:.3f} "
                  f"corr={am['aoa_corr']:.3f}")
        except Exception as e:
            print(f"[eval] AoA head skipped ({type(e).__name__}: {e})")

    ae_floor = safe_ae_floor(ae, test_pairs, cfg, device)
    metrics_summary = {"AE_floor": ae_floor,
                       "DDM": {"test_noise_metrics": test_metrics, "generation_metrics": gen_metrics}}
    metrics_summary = attach_rollout_metrics(metrics_summary, Path(args.checkpoint).resolve().parent, clip=0.075)
    save_json(metrics_summary, out / "metrics_summary.json")
    save_json(readabilify(metrics_summary), out / "metrics_summary_readable.json")
    csv_dir = out / "csv"; csv_dir.mkdir(parents=True, exist_ok=True)
    airfoil_df.to_csv(csv_dir / "gradient_ddpm_airfoil_statistics_per_sample.csv", index=False)
    print(f"[eval] generation: xy_mse={gen_metrics['xy_mse']:.3e}  xy_mae={gen_metrics['xy_mae']:.3e}  "
          f"shape_mse={gen_metrics['shape_mse']:.3e}")

    plot_dir = out / "plots" / "bezier_test"; plot_dir.mkdir(parents=True, exist_ok=True)
    plot_ae_reconstructions(ae, test_pairs["next_airfoils_np"], cfg, device,
                            plot_dir / "bezier_ae_reconstructions_gradient_ddpm.png", seed=cfg.seed)
    plot_true_vs_generated(
        ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
        plot_dir / "true_vs_generated_bezier_airfoils_gradient_ddpm.png",
        selected_case_indices=[108, 67, 52, 119, 42],
        use_rollout_final=True,
        rollout_ddim_steps=5,
        rollout_delta_clip=0.075,
        seed=cfg.seed,
    )
    plot_chain_comparison(ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
                          plot_dir / "bezier_latent_chain_gradient_ddpm.png",
                          idx=min(108, len(test_ds) - 1), seed=cfg.seed)
    plot_chainplot_inference(ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
                             plot_dir / "chainplot_inference.png", n_steps=3, seed=cfg.seed)

    try:
        plot_chainplot_inference(ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
                                 plot_dir / "chainplot_inference_case1017_wavy.png",
                                 case_num=1017, slice_range=(5, 11), n_steps=6, seed=cfg.seed)
    except Exception as e:
        print(f"[eval] wavy chainplot skipped ({type(e).__name__}: {e})")

    try:
        from .rollout import plot_rollout
        roll_summary = plot_rollout(ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
                                    out / "plots" / "rollout_inference.png", n_cases=4, ddim_steps=5,
                                    delta_clip=0.075)
        save_json(roll_summary, out / "plots" / "rollout_summary.json")
        print(f"[eval] plots -> {plot_dir}  | rollout final xy_mse mean={roll_summary['rollout_final_xy_mse_mean']:.3e}")
    except Exception as e:
        print(f"[eval] plots -> {plot_dir}  | rollout SKIPPED ({type(e).__name__}: {e})")

if __name__ == "__main__":
    main()
