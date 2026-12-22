from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass
class WavyAEConfig:
    """Config for re-training the Bezier autoencoder to better capture *wavy*
    (high mid-chord curvature) airfoils. Everything runs on chord-renormalized
    contours so the reconstruction floor is measured in a wave-meaningful frame.
    """
    data_dir: str = os.environ.get("AIRFOIL_DATA_DIR", "data/biased_data")
    output_dir: str = "outputs/wavy_ae"
    # the current AE (model_a) — used for warm-start and as the baseline to beat
    baseline_ae_checkpoint: str | None = None

    seed: int = 42
    device: str = "cuda"
    batch_size: int = 64
    epochs: int = 800
    lr: float = 1e-3
    use_scheduler: bool = True

    # --- architecture (current AE = 32 control points). Bump for more wave capacity. ---
    n_control_points: int = 32
    n_data_points: int = 192
    cp_layers: tuple = (64, 32)
    w_layers: tuple = (64, 32)
    w_multiplier: float = 2.0
    w_min: float = 0.1
    # only possible when n_control_points == 32 (must match the baseline architecture)
    warm_start_from_baseline: bool = True

    # --- wavy-focused training knobs ---
    # model_a uses reg_fac=2e-4; lower it so the control polygon may wiggle more.
    reg_fac: float = 5e-5
    # per-sample loss weight ~ clip((waviness / median_waviness) ** power, [min, max])
    wavy_weight_power: float = 1.5
    wavy_weight_min: float = 1.0
    wavy_weight_max: float = 6.0
    # extra loss matching local curvature (the waves) in decoded space
    curvature_loss_weight: float = 0.5
    # mid-chord band (in renormalized x) used for waviness + curvature emphasis
    mid_chord_lo: float = 0.2
    mid_chord_hi: float = 0.8

    # eval / logging
    eval_interval: int = 25
    stat_interval: int = 10

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
