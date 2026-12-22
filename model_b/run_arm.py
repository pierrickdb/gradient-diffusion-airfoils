"""Launch ONE experiment arm for the gradient delta-z DDPM.

Each arm changes exactly ONE lever versus the baseline (epsilon prediction,
neutral loss, 4-dim condition), so several arms run in parallel and isolate the
effect of each tool. This isolated copy uses overlapping step=5 trajectory pairs:
x_i -> x_{i+5}, x_{i+1} -> x_{i+6}, ...  Output dirs are distinct.

Usage (one process per arm, run them in parallel on the cluster):
    python run_arm.py baseline      # reference (epsilon, neutral) -- already trained as ..._frac100
    python run_arm.py isw2          # +ISW phase weighting (2,1,1,1)      [E2 magnitude]
    python run_arm.py x0            # +x0 prediction                       [E2 magnitude]
    python run_arm.py isw2_x0       # +ISW +x0 (interaction / stacking)
    python run_arm.py logmag        # +log-magnitude loss                  [E2 magnitude]
    python run_arm.py dirloss       # +direction loss (1-cos, raw latent)  [B direction]
    python run_arm.py progress      # +progress conditioning (cond_dim 5)  [B direction]
"""
import argparse
import hashlib
import json
import time
import os
from pathlib import Path

from gradient_diffusion_model.config import Config
from gradient_diffusion_model.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]
local_root = Path(__file__).resolve().parent

data_dir = Path(os.environ.get("AIRFOIL_DATA_DIR", REPO_ROOT / "data" / "biased_data"))

WAVY_AE_CHECKPOINT = REPO_ROOT / "autoencoder" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"

ARMS = {
    "baseline":    dict(),
    "isw2":        dict(isw_phase_weights=(2.0, 1.0, 1.0, 1.0)),
    "x0":          dict(prediction_type="x0"),
    "isw2_x0":     dict(isw_phase_weights=(2.0, 1.0, 1.0, 1.0), prediction_type="x0"),
    "logmag":      dict(log_mag_loss_weight=0.005),
    "dirloss":     dict(direction_loss_weight=1.0),
    "progress":    dict(use_progress_condition=True),

    "dirloss_x0":  dict(prediction_type="x0", direction_loss_weight=1.0),
    "x0_progress": dict(prediction_type="x0", use_progress_condition=True),

    "x0_progress_logmag": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.005),
    "x0_progress_logmag_bwd2grad": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.005,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir010": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.010,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir020": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.020,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir050": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.050,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir100": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.100,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir125": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.125,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag0005_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag001_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.001,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag002_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.002,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag0035_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0035,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag0075_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0075,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag010_bwd2grad_wavy_dir150": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.010,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0125": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_progress_max=0.125,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150_early025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_progress_max=0.25,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0375": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_progress_max=0.375,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150_early050": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_progress_max=0.50,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0625": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_progress_max=0.625,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir150_early075": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.150,
        direction_loss_progress_max=0.75,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir200": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.200,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir300": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.300,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir400": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.400,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_bwd2grad_wavy_dir500": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        gradient_mode="bwd2",
        direction_loss_weight=0.500,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_step2": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        step=2,
    ),
    "x0_progress_logmag_step3": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        step=3,
    ),
    "x0_progress_logmag_step5": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        step=5,
    ),
    "x0_progress_logmag0005": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.0005),
    "x0_progress_logmag001": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.001),
    "x0_progress_logmag002": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.002),
    "x0_progress_logmag0035": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.0035),
    "x0_progress_logmag0035_beta002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0035,
        beta_end=0.002,
    ),
    "x0_progress_logmag0035_beta001": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0035,
        beta_end=0.001,
    ),
    "x0_progress_logmag0035_bwd2grad": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0035,
        gradient_mode="bwd2",
    ),
    "x0_progress_logmag0035_dir002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0035,
        direction_loss_weight=0.02,
    ),
    "x0_progress_logmag0035_wavy_dir002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.0035,
        direction_loss_weight=0.02,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag0075": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.0075),
    "x0_progress_logmag010": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.010),
    "x0_progress_logmag015": dict(prediction_type="x0", use_progress_condition=True, log_mag_loss_weight=0.015),
    "x0_progress_logmag_dir005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        direction_loss_weight=0.05,
    ),
    "x0_progress_logmag_early_dir005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        direction_loss_weight=0.05,
        direction_loss_progress_max=0.25,
    ),
    "x0_progress_logmag_wavy_dir005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        direction_loss_weight=0.05,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_wavw05": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        waviness_weight_power=0.5,
    ),
    "x0_progress_logmag_early_bigstep_soft": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        delta_l2_weight_power=0.5,
        delta_l2_weight_progress_max=0.25,
        delta_l2_weight_clip=(1.0, 2.0),
    ),
    "x0_progress_logmag_wavy_bigstep_soft": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        waviness_weight_power=0.5,
        delta_l2_weight_power=0.5,
        delta_l2_weight_clip=(1.0, 2.0),
    ),
    "x0_progress_logmag_lr5e5": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
    ),
    "x0_progress_logmag_lr2e4": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=2e-4,
    ),
    "x0_progress_logmag_wide96": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        base_channels=96,
        time_dim=96,
    ),
    "x0_progress_logmag_lr5e5_dir002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        direction_loss_weight=0.02,
    ),
    "x0_progress_logmag_lr5e5_early_dir002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        direction_loss_weight=0.02,
        direction_loss_progress_max=0.25,
    ),
    "x0_progress_logmag_lr5e5_early_dir005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        direction_loss_weight=0.05,
        direction_loss_progress_max=0.25,
    ),
    "x0_progress_logmag_lr5e5_wavy_dir002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        direction_loss_weight=0.02,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_logmag_lr5e5_wavw025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        waviness_weight_power=0.25,
    ),
    "x0_progress_logmag_lr5e5_wavw05": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        waviness_weight_power=0.5,
    ),
    "x0_progress_logmag_stateaug025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_stateaug050": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        state_aug_prob=0.5,
        state_aug_std=0.50,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_stateaug_all025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        state_aug_prob=0.5,
        state_aug_std=0.25,
    ),
    "x0_progress_logmag_lr5e5_stateaug025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_lr5e5_stateaug050": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        state_aug_prob=0.5,
        state_aug_std=0.50,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_lr5e5_stateaug025_dir002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        direction_loss_weight=0.02,
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_selfcond": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        self_condition=True,
        self_condition_prob=0.5,
    ),
    "x0_progress_logmag_selfcond_lr5e5": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        self_condition=True,
        self_condition_prob=0.5,
    ),
    "x0_progress_logmag_selfcond_stateaug025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        self_condition=True,
        self_condition_prob=0.5,
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_selfcond_lr5e5_stateaug025": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        self_condition=True,
        self_condition_prob=0.5,
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_dirvec005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        direction_vector_loss_weight=0.05,
    ),
    "x0_progress_logmag_early_dirvec005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        direction_vector_loss_weight=0.05,
        direction_vector_loss_progress_max=0.25,
    ),
    "x0_progress_logmag_lr5e5_early_dirvec005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        direction_vector_loss_weight=0.05,
        direction_vector_loss_progress_max=0.25,
    ),
    "x0_progress_logmag_early_specialist": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        isw_phase_weights=(6.0, 1.0, 1.0, 1.0),
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_lr5e5_early_specialist": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        lr=5e-5,
        isw_phase_weights=(6.0, 1.0, 1.0, 1.0),
        state_aug_prob=0.5,
        state_aug_std=0.25,
        state_aug_progress_max=0.25,
    ),
    "x0_progress_logmag_hist_init": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        use_z_initial_condition=True,
    ),
    "x0_progress_logmag_hist_delta": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        use_z_from_initial_condition=True,
    ),
    "x0_progress_logmag_hist_both": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        use_z_initial_condition=True,
        use_z_from_initial_condition=True,
    ),
    "x0_progress_logmag_beta005": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        beta_end=0.005,
    ),
    "x0_progress_logmag_beta002": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        beta_end=0.002,
    ),
    "x0_progress_logmag_beta001": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        beta_end=0.001,
    ),

    "x0_progress_wavw": dict(prediction_type="x0", use_progress_condition=True, waviness_weight_power=1.5),
    "x0_progress_early_dir": dict(
        prediction_type="x0",
        use_progress_condition=True,
        direction_loss_weight=0.5,
        direction_loss_progress_max=0.25,
    ),
    "x0_progress_wavy_dir": dict(
        prediction_type="x0",
        use_progress_condition=True,
        direction_loss_weight=0.5,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_early_wavy_dir": dict(
        prediction_type="x0",
        use_progress_condition=True,
        direction_loss_weight=0.5,
        direction_loss_progress_max=0.25,
        direction_loss_delta_waviness_positive_only=True,
    ),
    "x0_progress_isw4": dict(
        prediction_type="x0",
        use_progress_condition=True,
        isw_phase_weights=(4.0, 1.0, 1.0, 1.0),
    ),
    "x0_progress_bigstepw": dict(
        prediction_type="x0",
        use_progress_condition=True,
        delta_l2_weight_power=1.0,
        delta_l2_weight_clip=(1.0, 4.0),
    ),
    "x0_progress_early_bigstepw": dict(
        prediction_type="x0",
        use_progress_condition=True,
        delta_l2_weight_power=1.0,
        delta_l2_weight_progress_max=0.25,
        delta_l2_weight_clip=(1.0, 4.0),
    ),
    "x0_progress_wavy_bigstepw": dict(
        prediction_type="x0",
        use_progress_condition=True,
        waviness_weight_power=1.5,
        delta_l2_weight_power=1.0,
        delta_l2_weight_clip=(1.0, 4.0),
    ),
    "x0_progress_logmag_bigstepw": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        delta_l2_weight_power=1.0,
        delta_l2_weight_clip=(1.0, 4.0),
    ),
    "x0_progress_logmag_early_bigstepw": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        delta_l2_weight_power=1.0,
        delta_l2_weight_progress_max=0.25,
        delta_l2_weight_clip=(1.0, 4.0),
    ),
    "x0_progress_logmag_wavy_bigstepw": dict(
        prediction_type="x0",
        use_progress_condition=True,
        log_mag_loss_weight=0.005,
        waviness_weight_power=1.5,
        delta_l2_weight_power=1.0,
        delta_l2_weight_clip=(1.0, 4.0),
    ),
}

def _file_md5(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "<missing>"
    return hashlib.md5(p.read_bytes()).hexdigest()

def _save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=list(ARMS), help="which experiment arm to train")
    ap.add_argument("--epochs", type=int, default=4500)
    ap.add_argument("--n_cases", type=int, default=None,
                    help="data-ablation (thesis O3): train on the first N training cases = optimization RUNS; default=all")
    ap.add_argument("--frac", type=float, default=100.0,
                    help="(legacy) %% of training cases; ignored when --n_cases is set")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed (tags output dir as _s<seed> when !=42); use >=3 seeds per regime (O3)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--output_root", type=str, default=None,
                    help="optional root for run outputs; default is this script's outputs/ directory")
    ap.add_argument("--train_waviness_filter", choices=["all", "smooth", "middle", "wavy"], default="all",
                    help="optional training-pair filter by target waviness third, applied after n_cases and before training")
    args = ap.parse_args()

    overrides = dict(ARMS[args.arm])
    seed_tag = "" if args.seed == 42 else f"_s{args.seed}"
    if args.n_cases is not None:
        abl_tag = f"n{args.n_cases}"
    elif args.frac != 100.0:
        abl_tag = f"frac{int(round(args.frac))}"
    else:
        abl_tag = "frac100"
    beta_end = float(overrides.pop("beta_end", 0.02))
    step = int(overrides.pop("step", 5))
    output_root = Path(args.output_root) if args.output_root else local_root / "outputs"
    wav_tag = "" if args.train_waviness_filter == "all" else f"_trainwav{args.train_waviness_filter}"
    cfg = Config(
        data_dir=str(data_dir),
        output_dir=str(output_root / f"gradient_ddpm_cp128_{args.arm}{wav_tag}_{abl_tag}{seed_tag}"),
        ae_checkpoint=str(WAVY_AE_CHECKPOINT),
        batch_size=32,
        epochs=args.epochs,
        step=step,
        beta_end=beta_end,
        eval_ddim_steps=5,
        eval_n_avg=8,
        seed=args.seed,
        n_train_cases=args.n_cases,
        data_fraction=args.frac,
        train_waviness_filter=args.train_waviness_filter,
        device=args.device,
        **overrides,
    )
    print("=" * 70)
    print(f"[arm] '{args.arm}'  lever overrides = {overrides or '(none = baseline)'}")
    print(f"  output_dir : {cfg.output_dir}")
    print(f"  ae_ckpt    : {WAVY_AE_CHECKPOINT}  exists={Path(WAVY_AE_CHECKPOINT).exists()}  md5={_file_md5(WAVY_AE_CHECKPOINT)}")
    if not Path(WAVY_AE_CHECKPOINT).exists():
        print("  WARNING: wavy 128-CP AE checkpoint not found -> run wavy_ae cp128 first.")
    print("=" * 70)
    t0 = time.time()
    train(cfg)
    elapsed = time.time() - t0
    _save_json(
        {
            "training_time_seconds": round(elapsed, 1),
            "model": "gradient_diffusion_model",
            "arm": args.arm,
            "n_train_cases": int(args.n_cases) if args.n_cases is not None else None,
            "data_fraction": float(args.frac),
            "train_waviness_filter": args.train_waviness_filter,
            "seed": int(args.seed),
            "step": int(step),
        },
        Path(cfg.output_dir) / "training_time.json",
    )
    print(f"[arm] training_time={elapsed / 60:.2f} min -> {Path(cfg.output_dir) / 'training_time.json'}")

if __name__ == "__main__":
    main()
