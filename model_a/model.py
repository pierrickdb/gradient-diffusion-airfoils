from __future__ import annotations
import json
import importlib
import importlib.util
import platform
import random
import socket
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    if __package__:
        from .bezier_ae import BezierAutoencoder as BAE, loss_reg_fn
        from .ddm.ddms import DDM
        from .ddm.samplers import BaselineSampler_AoA
        from .ddm.unets import UNET
        from .aoa_head import train_aoa_head
        from .metrics import airfoil_statistics, canonicalize_airfoil_loop, mean_stat, renorm_airfoil, shape_distance, test_evaluation_latent_new
        from .plotting.plotting_a import (
            plot_bezier_autoencoder_reconstructions,
            plot_bezier_control_points_only,
            plot_bezier_target_control_points,
            plot_bezier_chain_comparison_a_new,
            plot_bezier_test_samples,
            smooth_train_test_loss_plot,
            train_loss_plot,
            train_test_loss_plot,
            plot_true_vs_generated_airfoils_a_new,
            plot_tip_diagnostic_airfoils_a_new,
        )
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from bezier_ae import BezierAutoencoder as BAE, loss_reg_fn
    from ddm.ddms import DDM
    from ddm.samplers import BaselineSampler_AoA
    from ddm.unets import UNET
    from aoa_head import train_aoa_head
    from metrics import airfoil_statistics, canonicalize_airfoil_loop, mean_stat, renorm_airfoil, shape_distance, test_evaluation_latent_new
    from plotting.plotting_a import (
        plot_bezier_autoencoder_reconstructions,
        plot_bezier_control_points_only,
        plot_bezier_target_control_points,
        plot_bezier_chain_comparison_a_new,
        plot_bezier_test_samples,
        smooth_train_test_loss_plot,
        train_loss_plot,
        train_test_loss_plot,
        plot_true_vs_generated_airfoils_a_new,
        plot_tip_diagnostic_airfoils_a_new,
    )


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
DEVICE = "auto"
LOADING_AE = False
LOADING_DDM = False

TRAIN_FRACTION = 100.0
# data-ablation (thesis O3): absolute number of training optimization RUNS (cases). When set,
# it takes precedence over TRAIN_FRACTION. None = use all data (or fall back to TRAIN_FRACTION).
TRAIN_N_CASES = None
SEED = 123
GENERATION_METRIC_SEED = 42
BATCH_SIZE = 32
FORWARD_PLOT_IDX = 222
SAVE_DIFFUSION_PLOTS = True

#AE hyperparameters: match gradient_diffusion_model's wavy_ae cp128 checkpoint.
AE_N_CONTROL_POINTS = 128
AE_N_DATA_POINTS = 192
AE_CP_LAYERS = [384, 384, 256]
AE_W_LAYERS = [384, 256]
AE_BATCH_SIZE = 64
AE_EPOCHS = 500
AE_REG_FAC = 0.0002
AE_LR_INIT = 1e-3
AE_W_MIN = 0.1
AE_W_MULTIPLIER = 2
AE_FREE_W_MULTIPLIER = AE_W_MULTIPLIER
AE_UNRESTRICTED = False
AE_TIP_STRATEGY = "soft"          # "soft" → restricted_free_cp=3; "hard" → 6
AE_DECODER_MODE = "global"
AE_RESTRICTED_FREE_CP = 6 if AE_TIP_STRATEGY == "hard" else 3
AE_LATENT_CHANNELS = 3
# Use the true forward-compatible AE latent: padded weights/control points with fixed endpoints.
# The old z_ae_mode=True path applies cp_transform and does not reconstruct like forward().
AE_LATENT_N_DIM = AE_N_CONTROL_POINTS
AE_USE_SCHEDULER = True
AE_SCHED_T_MAX = AE_EPOCHS
AE_STAT_INTERVAL = 10
AE_MODEL_SAVE_INTERVAL = 100
AE_LOSS_CONFIG = None
AE_X_SCALER = [0.0, 1.0]
AE_Y_SCALER = [0.0, 1.0]

#DDM hyperparameters
DDM_NAME = "ddm_baseline"
# Geometry-only DDM loss. AoA is learned by a separate head below, so the AoA loss
# cannot backpropagate through the geometry UNet.
DDM_WEIGHTS = (1.0, 0.0)
DDM_APPLY_REG = False
DDM_REG_FACTOR = 10.0
DDM_REG_EXP = 20
DDM_PUNISH_TAIL_CROSSING = False
DDM_GEOM_REG_WEIGHT = 0.0
DDM_LOWER_SURFACE_WEIGHT = 1.0
DDM_LOSS_TYPE = "mse"   # aligned to gradient_diffusion_model (plain MSE, was huber 0.5)
DDM_HUBER_DELTA = 0.5
DDM_OPT_LR = 1e-3
DDM_OPT_BETAS = (0.9, 0.99)
DDM_OPT_EPS = 1e-8
DDM_OPT_WEIGHT_DECAY = 0.0
DDM_LR_SCHEDULER = "ReduceLROnPlateau"
DDM_RLROP_MODE = "min"
DDM_RLROP_FACTOR = 0.5
DDM_RLROP_PATIENCE = 600
DDM_TRAIN_EPOCHS = 4500
DDM_STATS_INTERVAL = 1
DDM_BATCH_TRAIN = 32    # aligned to gradient_diffusion_model (was 64)
DDM_BATCH_TEST = 32     # aligned to gradient_diffusion_model (was 64)
DDM_USE_THICKNESS_SAMPLE_WEIGHTING = False  # aligned to gradient (plain MSE, no thickness weighting; was True/2.2)
DDM_THICKNESS_WEIGHT_POWER = 2.2
DDM_THICKNESS_WEIGHT_MIN = 1.0
DDM_THICKNESS_WEIGHT_MAX = 6.0
DDM_XMAX_WEIGHT_BLEND = 0.25
DDM_XMAX_WEIGHT_POWER = 1.0
DDM_DECODED_THICKNESS_WEIGHT = 0.08
DDM_DECODED_THICKNESS_LE_WEIGHT = 2.2
DDM_DECODED_THICKNESS_LE_X = 0.35
DDM_DECODED_UPPER_CURVATURE_WEIGHT = 0.20
DDM_DECODED_UPPER_CURVATURE_X = 0.75
DDM_DECODED_FRONT_CONTOUR_WEIGHT = 0.08
DDM_DECODED_FRONT_CONTOUR_X = 0.30
DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT = 1.2
DDM_TIP_LOSS_WEIGHT = 0.5        # Tip-Loss: penalise leading-edge error in decoded space
DDM_TIP_LOSS_N_NEIGHBORS = 2     # tip + 2 neighbours per side = 5 points
DDM_STANDARDIZE_LATENTS = True
DDM_LATENT_STD_EPS = 1e-2  # floor for near-zero-variance dims (avoids division by ~0)
DDM_PRED_MODE = "epsilon"

#UNET hyperparameters
# Aligned to gradient_diffusion_model's SimpleGradientUNet1D: same CAPACITY/DEPTH
# (base 64, max 128 channels, one pooling level). Both UNets condition c by CONCAT and use NO
# FiLM. Was [64,128,256]/mid 256 (and embed_c=True, which double-fed c into the time vector).
UNET_CFG = {
    "N_dim": AE_LATENT_N_DIM,
    "latent_channels": AE_LATENT_CHANNELS,
    "down_channels": [64, 128],          # was [64,128,256] -> match gradient (base 64, one pool)
    "middle_channel": 128,               # was 256 -> match gradient mid 128
    "up_channels": [128, 64],            # was [256,128,64]
    "time_emb_dim": 64,
    "upsampling_factor": 2,
    "kernel_size": 3,
    "c_dim": 4,
    "c_dim_latent": 16,
    "c_net_hidden_layers": [16, 16],
    "c_net_activation": "GELU",
    "c_net_last_activation": "GELU",
    "time_net_activation": "GELU",
    "time_net_last_activation": "GELU",
    "block_activation": "GELU",
    "padding_mode": "circular",
    "block_norms": [True, True, True],   # [down, mid, up] flags; indexed [0]/[1]/[2] -> needs 3
    # CONDITIONING IS ALREADY APPLES-TO-APPLES WITH THE GRADIENT. This UNET uses NO FiLM
    # (film_conditioning defaults False -> self.input_film is None, the FiLM branch never runs),
    # and c is fed by CONCAT at the input: cond_emb/cond_map are built UNCONDITIONALLY in forward
    # (Z.453/459-460) and broadcast over the points -- exactly like SimpleGradientUNet1D's c_map.
    # embed_c only gates an EXTRA merge of c into the time vector; embed_c=False does NOT drop c.
    # -> embed_c=False so c is injected ONCE (input concat), matching the gradient (which does not
    #    also fold c into time). Remaining INTENTIONAL model_a design diffs vs gradient (not capacity
    #    confounds): cond_net embeds c 4->16 before concat (gradient concats raw c), GroupNorm on
    #    (gradient has none), upsampling_factor=2 (gradient none).
    "embed_c": False,
}

#Sampler hyperparameters
SAMPLER_CFG = {
    "T": 1000,
    "start_x": 1e-4,
    "end_x": 0.02,
    "start_alpha": 1e-4,
    "end_alpha": 0.26,
    "noise_std_x": 1.0,
    "noise_std_alpha": 1.0,
    "pred_mode": DDM_PRED_MODE,
    "use_ddim": False,
    "ddim_steps": None,
}

PARAMS_MEAN_STD = (
    np.array([5.77706996e-01, 5.57857561e06, 8.45231447e-01, 6.74824893e-02], dtype=np.float32),
    np.array([1.08413269e-01, 2.58187212e06, 2.02201674e-01, 2.32871706e-02], dtype=np.float32),
)
AOAS_MEAN_STD = (
    float(2.4129385890973016),
    float(1.479307173256286),
)

LOCAL_ROOT = Path(__file__).resolve().parent
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
AE_STATE_PATH = AE_CHECKPOINT_DIR / "ae_state_dict.pt"
AE_STATS_PATH = AE_CHECKPOINT_DIR / "ae_stats.pt"
DDM_STATE_PATH = DDM_CHECKPOINT_DIR / "ddm_unet_state_dict.pt"
DDM_STATS_PATH = DDM_CHECKPOINT_DIR / "ddm_stats.pt"
WAVY_AE_CHECKPOINT = LOCAL_ROOT.parent / "autoencoder" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"
AOA_HEAD_PATH = DDM_CHECKPOINT_DIR / "aoa_head.pt"

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

def normalize_with_stats(x, mean_std) -> np.ndarray:
    mean, std = mean_std
    arr = np.asarray(x, dtype=np.float32)
    return ((arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)).astype(np.float32)


def denormalize_tensor_with_stats(x: torch.Tensor, mean_std) -> torch.Tensor:
    mean, std = mean_std
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=x.device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=x.device)
    return x * std_t + mean_t


def _prepared_get(prepared: dict, *keys):
    for key in keys:
        if key in prepared:
            return prepared[key]
    available = ", ".join(sorted(prepared.keys()))
    raise KeyError(f"None of the keys {keys} found in prepared data. Available keys: {available}")


def _build_alpha_pairs_from_df(df_split: pd.DataFrame) -> np.ndarray:
    df_split = df_split.reset_index(drop=True).copy()
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    init_rows = (
        df_split.loc[df_split["initial"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    final_rows = (
        df_split.loc[df_split["final"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    pair_rows = init_rows[["case_num", "_row_idx"]].merge(
        final_rows[["case_num", "_row_idx"]],
        on="case_num",
        how="inner",
        suffixes=("_init", "_final"),
    ).sort_values("case_num")
    final_idx = pair_rows["_row_idx_final"].to_numpy(dtype=np.int64)
    return df_split.loc[final_idx, ["alpha"]].to_numpy(dtype=np.float32)


def _recover_alpha_arrays_from_data_dir():
    if DATA_DIR is None:
        raise KeyError("alpha_* arrays are missing and DATA_DIR is not set, so AoA values cannot be recovered.")
    data_dir = Path(DATA_DIR)
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    return {
        "alpha_train_np": _build_alpha_pairs_from_df(df_train),
        "alpha_val_np": _build_alpha_pairs_from_df(df_val),
        "alpha_test_np": _build_alpha_pairs_from_df(df_test),
    }


def _load_ae_stats_file(path: Path):
    if not path.exists():
        return {}
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def get_model_b_test_case_nums():
    data_dir = Path(DATA_DIR)
    _, df_test, _ = pd.read_pickle(data_dir / "train_test_val.pkl")
    step = 5
    case_nums = []
    for case_num, case_df in df_test.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        slices = sorted({int(s) for s in case_df["slice_num"].to_numpy()})
        if not slices:
            continue
        slice_set = set(slices)
        start_rows = case_df.loc[case_df["initial"] == 1]
        start_slice = int(start_rows["slice_num"].min()) if not start_rows.empty else int(slices[0])
        final_rows = case_df.loc[case_df["final"] == 1].sort_values("slice_num")
        final_slice = int(final_rows.iloc[-1]["slice_num"]) if not final_rows.empty else int(slices[-1])
        rollout_slices = [slice_num for slice_num in range(start_slice, final_slice + 1, step) if slice_num in slice_set]
        if not rollout_slices or rollout_slices[-1] != final_slice:
            rollout_slices.append(final_slice)
        if len(rollout_slices) >= 2:
            case_nums.append(int(case_num))
    return np.asarray(case_nums, dtype=np.int64)


def common_model_a_b_test_indices(case_nums_test_np):
    case_nums_a = np.asarray(case_nums_test_np, dtype=np.int64)
    case_nums_b = get_model_b_test_case_nums()
    common_cases = np.asarray(sorted(set(case_nums_a.tolist()).intersection(set(case_nums_b.tolist()))), dtype=np.int64)
    if len(common_cases) == 0:
        raise RuntimeError("No common test case_num values found between model_a and model_b.")
    indices = np.asarray([int(np.where(case_nums_a == case_num)[0][0]) for case_num in common_cases], dtype=np.int64)
    return indices, common_cases


def contour_extreme_x_error_l2(pred_xy: np.ndarray, true_xy: np.ndarray, extreme: str) -> float:
    if extreme == "tip":
        idx = int(np.argmin(true_xy[0]))
    elif extreme == "tail":
        idx = int(np.argmax(true_xy[0]))
    else:
        raise ValueError(f"unknown contour extreme: {extreme}")
    return float(np.linalg.norm(pred_xy[:, idx] - true_xy[:, idx]))


def evaluate_generation(
    bae_model,
    unet,
    sampler,
    init_xy_np,
    target_xy_np,
    c_np,
    alpha_true_np,
    device: str,
    case_nums_np=None,
    alpha_pred_override_np=None,
    latent_mean_std=None,
):
    c_scaled = normalize_with_stats(c_np, PARAMS_MEAN_STD)

    unet.eval()
    bae_model.eval()
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        bae_model.change_auto_batch(True)
        init_t = torch.from_numpy(np.asarray(init_xy_np, dtype=np.float32)).to(device)
        target_t = torch.from_numpy(np.asarray(target_xy_np, dtype=np.float32)).to(device)
        c_t = torch.from_numpy(c_scaled).to(device)
        alpha_t = torch.from_numpy(np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)).to(device)
        init_latent = bae_model.encode(init_t, return_z=True, normalize_output=False, scale_input=True)
        target_latent = bae_model.encode(target_t, return_z=True, normalize_output=False, scale_input=True)
        init_latent_model = (
            torch.from_numpy(normalize_latents_np(init_latent.detach().cpu().numpy(), latent_mean_std)).to(device)
            if latent_mean_std is not None
            else init_latent
        )
        target_latent_model = (
            torch.from_numpy(normalize_latents_np(target_latent.detach().cpu().numpy(), latent_mean_std)).to(device)
            if latent_mean_std is not None
            else target_latent
        )
        noise_x = torch.randn_like(target_latent_model)
        alpha_scaled_condition = normalize_with_stats(
            np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1),
            AOAS_MEAN_STD,
        )
        alpha_condition_t = torch.from_numpy(alpha_scaled_condition.astype(np.float32)).to(device)
        if DDM_WEIGHTS[1] == 0.0 and hasattr(sampler, "sample_airfoil_fixed_alpha"):
            gen_latent_model, alpha_scaled = sampler.sample_airfoil_fixed_alpha(
                unet, noise_x, alpha_condition_t, c_t, init_latent_model, T=sampler.T
            )
        else:
            noise_alpha = torch.randn_like(alpha_t)
            gen_latent_model, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent_model, T=sampler.T)
        gen_latent = denormalize_latents_tensor(gen_latent_model, latent_mean_std)
        gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False)
        bae_model.change_auto_batch(old_auto_batch)
        alpha_pred = denormalize_tensor_with_stats(alpha_scaled, AOAS_MEAN_STD)

    gen_xy_np = gen_xy.detach().cpu().numpy().astype(np.float32)
    gen_latent_np = gen_latent.detach().cpu().numpy().astype(np.float32)
    target_latent_np = target_latent.detach().cpu().numpy().astype(np.float32)
    alpha_pred_np = alpha_pred.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
    if alpha_pred_override_np is not None:
        alpha_pred_np = np.asarray(alpha_pred_override_np, dtype=np.float32).reshape(-1, 1)
    alpha_true_arr = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)

    # --- Model_Diagnose export: per-case RAW-AE latents (shared space, normalize_output=False)
    # + decoded airfoils + AoA, so the unified diagnostic can compare model_a one-shot vs the
    # gradient stepwise model. Always written (train OR load mode) so no retrain is needed.
    try:
        if OUTPUT_DIR is not None:
            init_latent_np = init_latent.detach().cpu().numpy().astype(np.float32)
            _diag_dir = ensure_dir(Path(OUTPUT_DIR))
            np.savez_compressed(
                _diag_dir / "diag_predictions_a.npz",
                case_nums=(np.asarray(case_nums_np).astype(np.int64)
                           if case_nums_np is not None else np.arange(len(gen_xy_np), dtype=np.int64)),
                z_init=init_latent_np, z_pred_final=gen_latent_np, z_true_final=target_latent_np,
                xy_init=np.asarray(init_xy_np, dtype=np.float32),
                xy_pred_final=gen_xy_np, xy_true_final=np.asarray(target_xy_np, dtype=np.float32),
                aoa_pred=alpha_pred_np.reshape(-1), aoa_true=alpha_true_arr.reshape(-1),
            )
            print(f"[Model_Diagnose] saved per-case predictions -> {_diag_dir / 'diag_predictions_a.npz'}")
    except Exception as _e:
        print(f"[Model_Diagnose] export skipped ({type(_e).__name__}: {_e})")

    gen_xy_r_list = []
    target_xy_r_list = []
    kept_indices = []
    dropped_indices = []
    target_xy_np_arr = np.asarray(target_xy_np, dtype=np.float32)
    for i, (gen_xy_i, target_xy_i) in enumerate(zip(gen_xy_np, target_xy_np_arr)):
        gen_xy_ri = renorm_airfoil(gen_xy_i)
        target_xy_ri = renorm_airfoil(target_xy_i)
        if (
            gen_xy_ri is None
            or target_xy_ri is None
            or np.asarray(gen_xy_ri).ndim != 2
            or np.asarray(target_xy_ri).ndim != 2
            or np.asarray(gen_xy_ri).shape != np.asarray(target_xy_ri).shape
            or not np.all(np.isfinite(gen_xy_ri))
            or not np.all(np.isfinite(target_xy_ri))
        ):
            dropped_indices.append(int(i))
            continue
        gen_xy_r_list.append(np.asarray(gen_xy_ri, dtype=np.float32))
        target_xy_r_list.append(np.asarray(target_xy_ri, dtype=np.float32))
        kept_indices.append(int(i))

    if not kept_indices:
        raise RuntimeError(
            "No valid generated airfoils after renorm in evaluate_generation. "
            f"generated_shape={gen_xy_np.shape}, "
            f"generated_has_nan={bool(np.isnan(gen_xy_np).any())}, "
            f"generated_has_inf={bool(np.isinf(gen_xy_np).any())}"
        )

    gen_xy_r = np.stack(gen_xy_r_list, axis=0).astype(np.float32)
    target_xy_r = np.stack(target_xy_r_list, axis=0).astype(np.float32)
    diff = gen_xy_r - target_xy_r
    sample_xy_mse = np.mean(diff ** 2, axis=(1, 2))
    sample_xy_mae = np.mean(np.abs(diff), axis=(1, 2))
    tip_l2_vals = []
    tail_l2_vals = []
    tip_upper_1_l2_vals = []
    tip_lower_1_l2_vals = []

    def _nearest_side_point_error(gen_xy_i: np.ndarray, target_xy_i: np.ndarray, side: str) -> float:
        tip_idx_i = int(np.argmin(target_xy_i[0]))
        tip_x_i = float(target_xy_i[0, tip_idx_i])
        tip_y_i = float(target_xy_i[1, tip_idx_i])
        front_mask = target_xy_i[0] <= (tip_x_i + 0.12)
        if side == "upper":
            side_mask = front_mask & (target_xy_i[1] >= tip_y_i)
        else:
            side_mask = front_mask & (target_xy_i[1] <= tip_y_i)
        candidate_idx = np.where(side_mask)[0]
        if candidate_idx.size == 0:
            return float("nan")
        candidate_idx = candidate_idx[np.argsort(target_xy_i[0, candidate_idx])]
        shoulder_idx = int(candidate_idx[min(1, len(candidate_idx) - 1)])
        target_point = target_xy_i[:, shoulder_idx]
        gen_points = np.transpose(gen_xy_i, (1, 0))
        return float(np.min(np.linalg.norm(gen_points - target_point[None, :], axis=1)))

    for gen_xy_i, target_xy_i in zip(gen_xy_r, target_xy_r):
        tip_l2_vals.append(contour_extreme_x_error_l2(gen_xy_i, target_xy_i, "tip"))
        tail_l2_vals.append(contour_extreme_x_error_l2(gen_xy_i, target_xy_i, "tail"))
        tip_upper_1_l2_vals.append(_nearest_side_point_error(gen_xy_i, target_xy_i, side="upper"))
        tip_lower_1_l2_vals.append(_nearest_side_point_error(gen_xy_i, target_xy_i, side="lower"))

    geom_gen_list = []
    geom_true_list = []
    rows = []
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    shape_pair_count = 0
    contour_ok = 0
    case_nums_arr = None if case_nums_np is None else np.asarray(case_nums_np)
    case_nums_valid = None if case_nums_arr is None else case_nums_arr[kept_indices]
    alpha_true_valid = alpha_true_arr[kept_indices]
    alpha_pred_valid = alpha_pred_np[kept_indices]
    gen_latent_valid = gen_latent_np[kept_indices]
    target_latent_valid = target_latent_np[kept_indices]
    for i in range(len(gen_xy_r)):
        stats_gen = airfoil_statistics(gen_xy_r[i])
        stats_true = airfoil_statistics(target_xy_r[i])
        if stats_gen is not None:
            contour_ok += 1
            geom_gen_list.append(stats_gen)
        if stats_true is not None:
            geom_true_list.append(stats_true)
        shape_dist = shape_distance(gen_xy_r[i], target_xy_r[i])
        if shape_dist is not None:
            shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
            shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
            shape_pair_count += shape_dist["numel"]

        row = {
            "sample_index": int(kept_indices[i]),
            "case_num": int(case_nums_valid[i]) if case_nums_valid is not None and i < len(case_nums_valid) else None,
            "xy_mse": float(sample_xy_mse[i]),
            "xy_mae": float(sample_xy_mae[i]),
            "aoa_true": float(alpha_true_valid[i, 0]),
            "aoa_pred": float(alpha_pred_valid[i, 0]),
            "latent_l2": float(np.mean((gen_latent_valid[i] - target_latent_valid[i]) ** 2)),
            "geom_gen_ok": stats_gen is not None,
            "geom_true_ok": stats_true is not None,
            "contour_extraction_ok": stats_gen is not None,
        }
        if stats_gen is not None:
            row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
        if stats_true is not None:
            row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
        rows.append(row)

    worst_xy_idx = int(np.nanargmax(sample_xy_mse)) if len(sample_xy_mse) else None
    alpha_err = alpha_pred_valid - alpha_true_valid
    metrics = {
        "metric_definition": "model a",
        "generated_samples": int(len(gen_xy_r)),
        "dropped_invalid_samples": int(len(dropped_indices)),
        "xy_mse": float(np.mean(diff ** 2)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "xy_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "xy_mse_sample_mean": float(np.nanmean(sample_xy_mse)),
        "xy_mse_sample_median": float(np.nanmedian(sample_xy_mse)),
        "xy_mse_sample_p90": float(np.nanpercentile(sample_xy_mse, 90)),
        "xy_mse_sample_p95": float(np.nanpercentile(sample_xy_mse, 95)),
        "xy_mse_sample_max": float(np.nanmax(sample_xy_mse)),
        "xy_mae_sample_mean": float(np.nanmean(sample_xy_mae)),
        "xy_mae_sample_median": float(np.nanmedian(sample_xy_mae)),
        "xy_worst_sample_index": worst_xy_idx,
        "xy_worst_case_num": int(case_nums_valid[worst_xy_idx]) if case_nums_valid is not None and worst_xy_idx is not None else None,
        "shape_mse": float(shape_mse_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "shape_mae": float(shape_mae_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "tip_error_l2": float(np.nanmean(np.asarray(tip_l2_vals, dtype=np.float32))) if tip_l2_vals else float("nan"),
        "tail_error_l2": float(np.nanmean(np.asarray(tail_l2_vals, dtype=np.float32))) if tail_l2_vals else float("nan"),
        "tip_upper_1_error_l2": float(np.nanmean(np.asarray(tip_upper_1_l2_vals, dtype=np.float32))) if tip_upper_1_l2_vals else float("nan"),
        "tip_lower_1_error_l2": float(np.nanmean(np.asarray(tip_lower_1_l2_vals, dtype=np.float32))) if tip_lower_1_l2_vals else float("nan"),
        "latent_mse": float(np.mean((gen_latent_valid - target_latent_valid) ** 2)),
        "aoa_mae": float(np.mean(np.abs(alpha_err))),
        "aoa_rmse": float(np.sqrt(np.mean(alpha_err ** 2))),
        "aoa_true_mean": float(np.mean(alpha_true_valid)),
        "aoa_true_std": float(np.std(alpha_true_valid)),
        "aoa_pred_mean": float(np.mean(alpha_pred_valid)),
        "aoa_pred_std": float(np.std(alpha_pred_valid)),
        "aoa_bias": float(np.mean(alpha_err)),
        "aoa_corr": float(np.corrcoef(alpha_true_valid.reshape(-1), alpha_pred_valid.reshape(-1))[0, 1]) if len(alpha_true_valid) > 1 else float("nan"),
        "contour_extraction_success_rate": float(contour_ok / len(gen_xy_r)) if len(gen_xy_r) else float("nan"),
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat(geom_gen_list, "max_thickness"),
            "max_thickness_true": mean_stat(geom_true_list, "max_thickness"),
            "mean_thickness_generated": mean_stat(geom_gen_list, "mean_thickness"),
            "mean_thickness_true": mean_stat(geom_true_list, "mean_thickness"),
            "x_max_thickness_generated": mean_stat(geom_gen_list, "x_max_thickness"),
            "x_max_thickness_true": mean_stat(geom_true_list, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat(geom_gen_list, "max_camber_abs"),
            "max_camber_abs_true": mean_stat(geom_true_list, "max_camber_abs"),
            "mean_camber_generated": mean_stat(geom_gen_list, "mean_camber"),
            "mean_camber_true": mean_stat(geom_true_list, "mean_camber"),
            "x_max_camber_abs_generated": mean_stat(geom_gen_list, "x_max_camber_abs"),
            "x_max_camber_abs_true": mean_stat(geom_true_list, "x_max_camber_abs"),
            "le_thickness_mean_generated": mean_stat(geom_gen_list, "le_thickness_mean"),
            "le_thickness_mean_true": mean_stat(geom_true_list, "le_thickness_mean"),
            "le_thickness_max_generated": mean_stat(geom_gen_list, "le_thickness_max"),
            "le_thickness_max_true": mean_stat(geom_true_list, "le_thickness_max"),
            "le_camber_mean_generated": mean_stat(geom_gen_list, "le_camber_mean"),
            "le_camber_mean_true": mean_stat(geom_true_list, "le_camber_mean"),
        },
    }
    if dropped_indices:
        print(
            "evaluate_generation dropped invalid samples after renorm:",
            dropped_indices[:20],
            "(truncated)" if len(dropped_indices) > 20 else "",
        )
    return metrics, pd.DataFrame(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    def _default(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return str(value)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)


def _format_metric_float(value: float):
    if not np.isfinite(value):
        return value
    abs_value = abs(float(value))
    if abs_value != 0.0 and abs_value < 1e-3:
        return f"{float(value):.6e}"
    return value


def format_metrics_for_readability(obj):
    if isinstance(obj, dict):
        return {key: format_metrics_for_readability(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [format_metrics_for_readability(value) for value in obj]
    if isinstance(obj, tuple):
        return [format_metrics_for_readability(value) for value in obj]
    if isinstance(obj, (float, np.floating)):
        return _format_metric_float(float(obj))
    return obj


def compute_thickness_sample_weights(target_xy_np: np.ndarray) -> np.ndarray:
    thicknesses = []
    x_max_thicknesses = []
    for xy in np.asarray(target_xy_np, dtype=np.float32):
        stats = airfoil_statistics(renorm_airfoil(xy))
        if stats is None or not np.isfinite(stats.get("max_thickness", np.nan)):
            thicknesses.append(np.nan)
            x_max_thicknesses.append(np.nan)
        else:
            thicknesses.append(float(stats["max_thickness"]))
            x_max_thicknesses.append(float(stats.get("x_max_thickness", np.nan)))
    thicknesses = np.asarray(thicknesses, dtype=np.float32)
    x_max_thicknesses = np.asarray(x_max_thicknesses, dtype=np.float32)
    finite_mask = np.isfinite(thicknesses) & np.isfinite(x_max_thicknesses)
    if not np.any(finite_mask):
        return np.ones(len(thicknesses), dtype=np.float32)

    finite_t = thicknesses[finite_mask]
    t_min = float(np.min(finite_t))
    t_max = float(np.max(finite_t))
    denom = max(t_max - t_min, 1e-8)
    normalized = np.ones_like(thicknesses, dtype=np.float32)
    normalized[finite_mask] = (thicknesses[finite_mask] - t_min) / denom
    thickness_focus = np.power(1.0 - normalized, DDM_THICKNESS_WEIGHT_POWER)

    finite_x = x_max_thicknesses[finite_mask]
    x_min = float(np.min(finite_x))
    x_max = float(np.max(finite_x))
    x_denom = max(x_max - x_min, 1e-8)
    x_normalized = np.ones_like(x_max_thicknesses, dtype=np.float32)
    x_normalized[finite_mask] = (x_max_thicknesses[finite_mask] - x_min) / x_denom
    x_focus = np.power(1.0 - x_normalized, DDM_XMAX_WEIGHT_POWER)

    combined_focus = thickness_focus
    combined_focus[finite_mask] = (
        (1.0 - DDM_XMAX_WEIGHT_BLEND) * thickness_focus[finite_mask]
        + DDM_XMAX_WEIGHT_BLEND * x_focus[finite_mask]
    )
    weights = DDM_THICKNESS_WEIGHT_MIN + (DDM_THICKNESS_WEIGHT_MAX - DDM_THICKNESS_WEIGHT_MIN) * combined_focus
    weights = np.where(finite_mask, weights, 1.0).astype(np.float32)
    return weights


def save_loss_csv(path: Path, epochs, losses) -> None:
    pd.DataFrame({
        "epoch": list(epochs),
        "loss": list(losses),
    }).to_csv(path, index=False)


def as_list(values):
    if isinstance(values, np.ndarray):
        return values.tolist()
    return list(values)


def moving_average(values, window: int):
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return vals
    series = pd.Series(vals)
    return series.rolling(window=int(window), min_periods=1).mean().to_numpy()


def plateau_summary(epochs, losses, smooth_window=200, future_window=200, thresholds=(0.01, 0.005)):
    epochs_arr = np.asarray(list(epochs), dtype=np.int64)
    losses_arr = np.asarray(list(losses), dtype=np.float64)
    if epochs_arr.size == 0 or losses_arr.size == 0:
        return {
            "smooth_window": int(smooth_window),
            "future_window": int(future_window),
            "best_epoch_smooth": None,
            "best_loss_smooth": None,
            "plateau_epoch_rel_1pct": None,
            "plateau_epoch_rel_0p5pct": None,
        }

    smooth = moving_average(losses_arr, smooth_window)
    best_idx = int(np.argmin(smooth))
    summary = {
        "smooth_window": int(smooth_window),
        "future_window": int(future_window),
        "best_epoch_smooth": int(epochs_arr[best_idx]),
        "best_loss_smooth": float(smooth[best_idx]),
    }

    threshold_map = {
        0.01: "plateau_epoch_rel_1pct",
        0.005: "plateau_epoch_rel_0p5pct",
    }
    for thr in thresholds:
        found_epoch = None
        for i in range(max(0, len(smooth) - int(future_window))):
            current = float(smooth[i])
            future_min = float(np.min(smooth[i:i + int(future_window)]))
            rel_improvement = 0.0 if current <= 1e-12 else (current - future_min) / current
            if rel_improvement <= float(thr):
                found_epoch = int(epochs_arr[i])
                break
        summary[threshold_map.get(float(thr), f"plateau_epoch_rel_{thr}")] = found_epoch
    return summary


def _flatten_metrics(section: str, data, prefix=""):
    rows = []
    if isinstance(data, dict):
        for key, value in data.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten_metrics(section, value, next_prefix))
    elif isinstance(data, (list, tuple)):
        for idx, value in enumerate(data):
            next_prefix = f"{prefix}[{idx}]"
            rows.extend(_flatten_metrics(section, value, next_prefix))
    else:
        rows.append({
            "section": section,
            "metric": prefix,
            "value": data,
        })
    return rows


def save_metrics_summary_csv(path: Path, ae_metrics: dict, ddm_metrics: dict) -> None:
    rows = []
    rows.extend(_flatten_metrics("AE", ae_metrics))
    rows.extend(_flatten_metrics("DDM", ddm_metrics))
    df = pd.DataFrame(rows)
    if "value" in df.columns:
        df["value"] = df["value"].apply(
            lambda v: _format_metric_float(float(v)) if isinstance(v, (float, np.floating)) else v
        )
    df.to_csv(path, index=False)


def build_repro_metadata(device: str) -> dict:
    meta = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": device,
        "seed": SEED,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "ae_config": {
            "n_control_points": AE_N_CONTROL_POINTS,
            "n_data_points": AE_N_DATA_POINTS,
            "cp_layers": AE_CP_LAYERS,
            "w_layers": AE_W_LAYERS,
            "batch_size": AE_BATCH_SIZE,
            "epochs": AE_EPOCHS,
            "reg_fac": AE_REG_FAC,
            "lr_init": AE_LR_INIT,
            "T_max": AE_SCHED_T_MAX,
            "x_scaler": AE_X_SCALER,
            "y_scaler": AE_Y_SCALER,
            "latent_channels": AE_LATENT_CHANNELS,
            "latent_n_dim": AE_LATENT_N_DIM,
            "loading_ae": LOADING_AE,
        },
        "ddm_config": {
        "weights": DDM_WEIGHTS,
        "loss_type": DDM_LOSS_TYPE,
        "huber_delta": DDM_HUBER_DELTA,
        "train_epochs": DDM_TRAIN_EPOCHS,
            "sampler_cfg": SAMPLER_CFG,
            "unet_cfg": UNET_CFG,
            "params_mean_std": [PARAMS_MEAN_STD[0].tolist(), PARAMS_MEAN_STD[1].tolist()],
            "aoas_mean_std": list(AOAS_MEAN_STD),
            "loading_ddm": LOADING_DDM,
            "standardize_latents": DDM_STANDARDIZE_LATENTS,
            "latent_std_eps": DDM_LATENT_STD_EPS,
        },
    }
    if device == "cuda" and torch.cuda.is_available():
        meta["cuda_device_name"] = torch.cuda.get_device_name(0)
        meta["cuda_version"] = torch.version.cuda
    return meta

#returns only a subset of the training data. Arrays are 1 row per case (init->final), ordered by
#case_num, so [:n_keep] keeps the first n_keep optimization RUNS -- the identical rule the gradient
#model uses, so both train on the SAME cases. TRAIN_N_CASES (absolute) wins over TRAIN_FRACTION (%).
def subset_fraction(*arrays):
    n_total = len(arrays[0])
    if TRAIN_N_CASES is not None:
        n_keep = max(1, min(int(TRAIN_N_CASES), n_total))
    elif TRAIN_FRACTION >= 100.0:
        return arrays
    else:
        n_keep = max(1, int(round(n_total * (TRAIN_FRACTION / 100.0))))
    print(f"[data_ablation] model_a: keep {n_keep}/{n_total} training cases (runs)")
    return tuple(arr[:n_keep] for arr in arrays)


def build_ae() -> BAE:
    return BAE(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=AE_BATCH_SIZE,
        auto_batch=True,
        w_multiplier=AE_W_MULTIPLIER,
        w_min=AE_W_MIN,
        unrestricted=AE_UNRESTRICTED,
        x_scaler=AE_X_SCALER,
        y_scaler=AE_Y_SCALER,
    )


def build_unet() -> UNET:
    return UNET(**UNET_CFG)


def build_sampler() -> BaselineSampler_AoA:
    return BaselineSampler_AoA(**SAMPLER_CFG)


def normalize_xy(x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 0, :] = (x[:, 0, :] - AE_X_SCALER[0]) * AE_X_SCALER[1]
    x[:, 1, :] = (x[:, 1, :] - AE_Y_SCALER[0]) * AE_Y_SCALER[1]
    return x

#xy -> latent
def encode_airfoils(bae_model: BAE, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    bae_model.eval()
    encoded = []
    with torch.no_grad():
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), batch_size):
            end = min(start + batch_size, len(x_np))
            x_batch = torch.from_numpy(normalize_xy(x_np[start:end])).to(device)
            z_batch = bae_model.encode(x_batch, return_z=True, normalize_output=False)
            encoded.append(z_batch.detach().cpu().numpy().astype(np.float32))
        try:
            bae_model.change_auto_batch(False)
        except Exception:
            pass
    return np.concatenate(encoded, axis=0) if encoded else np.empty((0,), dtype=np.float32)


def fit_latent_mean_std(*latent_arrays: np.ndarray):
    stacked = np.concatenate([np.asarray(arr, dtype=np.float32) for arr in latent_arrays if len(arr)], axis=0)
    mean = np.mean(stacked, axis=0, keepdims=True).astype(np.float32)
    std = np.std(stacked, axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(std, DDM_LATENT_STD_EPS).astype(np.float32)
    return mean, std


def normalize_latents_np(latents: np.ndarray, latent_mean_std):
    if latent_mean_std is None:
        return np.asarray(latents, dtype=np.float32)
    mean, std = latent_mean_std
    return ((np.asarray(latents, dtype=np.float32) - mean) / std).astype(np.float32)


def denormalize_latents_tensor(latents: torch.Tensor, latent_mean_std):
    if latent_mean_std is None:
        return latents
    mean, std = latent_mean_std
    mean_t = torch.as_tensor(mean, dtype=latents.dtype, device=latents.device)
    std_t = torch.as_tensor(std, dtype=latents.dtype, device=latents.device)
    return latents * std_t + mean_t


def latent_mean_std_from_ddm_stats(ddm_stats):
    if not ddm_stats:
        return None
    latent_norm = ddm_stats.get("latent_normalization", {}) if isinstance(ddm_stats, dict) else {}
    if not latent_norm.get("enabled", False):
        return None
    mean = np.asarray(latent_norm["mean"], dtype=np.float32)
    std = np.asarray(latent_norm["std"], dtype=np.float32)
    return mean, std

def train_ae(bae_model: BAE, train_np: np.ndarray, test_np: np.ndarray, device: str) -> dict:
    bezier_train = torch.tensor(normalize_xy(train_np), dtype=torch.float32)
    bezier_test = torch.tensor(normalize_xy(test_np), dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(bezier_train), batch_size=AE_BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(bezier_test), batch_size=AE_BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(bae_model.parameters(), lr=AE_LR_INIT)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=AE_SCHED_T_MAX)
        if AE_USE_SCHEDULER
        else None
    )
    ae_stats = {"train_loss": [], "test_loss": []}
    bae_model.to(device)
    best_test_loss = float("inf")

    for epoch in range(AE_EPOCHS):
        bae_model.train()
        train_loss_sum = 0.0
        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            y, _, _, cp, w = bae_model(x_batch)
            loss = loss_reg_fn(y, x_batch, cp, w, reg_fac=AE_REG_FAC)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * x_batch.shape[0]
        if scheduler is not None:
            scheduler.step()

        bae_model.eval()
        test_loss_sum = 0.0
        with torch.no_grad():
            for (x_batch,) in test_loader:
                x_batch = x_batch.to(device)
                y, _, _, cp, w = bae_model(x_batch)
                loss = loss_reg_fn(y, x_batch, cp, w, reg_fac=AE_REG_FAC)
                test_loss_sum += loss.item() * x_batch.shape[0]

        train_loss = train_loss_sum / max(1, len(bezier_train))
        test_loss = test_loss_sum / max(1, len(bezier_test))
        ae_stats["train_loss"].append(float(train_loss))
        ae_stats["test_loss"].append(float(test_loss))
        if test_loss < best_test_loss:
            best_test_loss = float(test_loss)
            torch.save(bae_model.state_dict(), AE_STATE_PATH)
        if epoch == 0 or (epoch + 1) % max(1, AE_STAT_INTERVAL) == 0 or epoch + 1 == AE_EPOCHS:
            print(f"AE[{epoch + 1}] train={train_loss:.6e}, test={test_loss:.6e}")

    if AE_STATE_PATH.exists():
        bae_model.load_state_dict(torch.load(AE_STATE_PATH, map_location=device, weights_only=False))
    bae_model.eval()
    return ae_stats

#train / load AE 
def train_or_load_ae(bae_model: BAE, train_np: np.ndarray, test_np: np.ndarray, device: str):
    ensure_dir(AE_CHECKPOINT_DIR)
    if LOADING_AE and WAVY_AE_CHECKPOINT.exists():
        print(f"Loading shared wavy_ae checkpoint: {WAVY_AE_CHECKPOINT}")
        ckpt = torch.load(WAVY_AE_CHECKPOINT, map_location=device, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        bae_model.load_state_dict(state_dict)
        bae_model.to(device)
        bae_model.eval()
        ae_stats = ckpt.get("stats", {}) if isinstance(ckpt, dict) else {}
        torch.save(state_dict, AE_STATE_PATH)
        torch.save(ae_stats, AE_STATS_PATH)
        return bae_model, ae_stats, True
    if LOADING_AE and AE_STATE_PATH.exists() and not AE_STATS_PATH.exists():
        print("AE state exists but stats are missing; proceeding with checkpoint load and empty stats.")
    #take checkpoint if exist
    if LOADING_AE and AE_STATE_PATH.exists():
        print(f"Loading AE checkpoint: {AE_STATE_PATH}")
        checkpoint = torch.load(AE_STATE_PATH, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        bae_model.load_state_dict(state_dict)
        bae_model.to(device)
        bae_model.eval()
        ae_stats = _load_ae_stats_file(AE_STATS_PATH)
        return bae_model, ae_stats, True
    
    #or train fresh
    print("Training AE from scratch.")
    ae_stats = train_ae(bae_model, train_np, test_np, device=device)
    torch.save(bae_model.state_dict(), AE_STATE_PATH)
    torch.save(ae_stats, AE_STATS_PATH)
    return bae_model, ae_stats, False

# train when not loading 
def train_ddm(
    bae_model: BAE,
    init_train_np: np.ndarray,
    target_train_np: np.ndarray,
    c_train_np: np.ndarray,
    alpha_train_np: np.ndarray,
    init_test_np: np.ndarray,
    target_test_np: np.ndarray,
    c_test_np: np.ndarray,
    alpha_test_np: np.ndarray,
    device: str,
):
    latent_train = encode_airfoils(bae_model, target_train_np, device=device)
    latent_init_train = encode_airfoils(bae_model, init_train_np, device=device)
    latent_test = encode_airfoils(bae_model, target_test_np, device=device)
    latent_init_test = encode_airfoils(bae_model, init_test_np, device=device)
    latent_mean_std = fit_latent_mean_std(latent_train, latent_init_train) if DDM_STANDARDIZE_LATENTS else None
    if latent_mean_std is not None:
        latent_mean, latent_std = latent_mean_std
        print(
            "DDM latent standardization active:",
            f"mean={float(np.mean(latent_mean)):.4f},",
            f"std_mean={float(np.mean(latent_std)):.4f},",
            f"std_min={float(np.min(latent_std)):.4e},",
            f"std_max={float(np.max(latent_std)):.4f}",
        )
        print(f"DDM prediction mode: {DDM_PRED_MODE}")
        latent_train = normalize_latents_np(latent_train, latent_mean_std)
        latent_init_train = normalize_latents_np(latent_init_train, latent_mean_std)
        latent_test = normalize_latents_np(latent_test, latent_mean_std)
        latent_init_test = normalize_latents_np(latent_init_test, latent_mean_std)
    train_sample_weights_np = compute_thickness_sample_weights(target_train_np) if DDM_USE_THICKNESS_SAMPLE_WEIGHTING else np.ones(len(target_train_np), dtype=np.float32)

    if DDM_USE_THICKNESS_SAMPLE_WEIGHTING:
        finite_weights = train_sample_weights_np[np.isfinite(train_sample_weights_np)]
        if finite_weights.size > 0:
            print(
                "DDM thickness sample weighting active:",
                f"min={float(np.min(finite_weights)):.3f},",
                f"mean={float(np.mean(finite_weights)):.3f},",
                f"max={float(np.max(finite_weights)):.3f}",
            )

    dataset_train = TensorDataset(
        torch.from_numpy(latent_train.astype(np.float32)),
        torch.from_numpy(normalize_with_stats(np.asarray(alpha_train_np, dtype=np.float32).reshape(-1, 1), AOAS_MEAN_STD)),
        torch.from_numpy(normalize_with_stats(np.asarray(c_train_np, dtype=np.float32), PARAMS_MEAN_STD)),
        torch.from_numpy(latent_init_train.astype(np.float32)),
        torch.from_numpy(train_sample_weights_np.astype(np.float32)),
    )
    dataset_test = TensorDataset(
        torch.from_numpy(latent_test.astype(np.float32)),
        torch.from_numpy(normalize_with_stats(np.asarray(alpha_test_np, dtype=np.float32).reshape(-1, 1), AOAS_MEAN_STD)),
        torch.from_numpy(normalize_with_stats(np.asarray(c_test_np, dtype=np.float32), PARAMS_MEAN_STD)),
        torch.from_numpy(latent_init_test.astype(np.float32)),
    )

    unet = build_unet().to(device)
    sampler = build_sampler()
    ddm = DDM(
        unet=unet,
        sampler=sampler,
        bae_model=bae_model,
        params_mean_std=PARAMS_MEAN_STD,
        aoas_mean_std=AOAS_MEAN_STD,
        name=DDM_NAME,
        weights=DDM_WEIGHTS,
        apply_reg=DDM_APPLY_REG,
        reg_factor=DDM_REG_FACTOR,
        reg_exp=DDM_REG_EXP,
        punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
        geom_reg_weight=DDM_GEOM_REG_WEIGHT,
        lower_surface_weight=DDM_LOWER_SURFACE_WEIGHT,
        decoded_thickness_weight=DDM_DECODED_THICKNESS_WEIGHT,
        decoded_thickness_le_weight=DDM_DECODED_THICKNESS_LE_WEIGHT,
        decoded_thickness_le_x=DDM_DECODED_THICKNESS_LE_X,
        decoded_upper_curvature_weight=DDM_DECODED_UPPER_CURVATURE_WEIGHT,
        decoded_upper_curvature_x=DDM_DECODED_UPPER_CURVATURE_X,
        decoded_front_contour_weight=DDM_DECODED_FRONT_CONTOUR_WEIGHT,
        decoded_front_contour_x=DDM_DECODED_FRONT_CONTOUR_X,
        decoded_front_contour_lower_weight=DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT,
        tip_loss_weight=DDM_TIP_LOSS_WEIGHT,
        tip_loss_n_neighbors=DDM_TIP_LOSS_N_NEIGHBORS,
        loss_type=DDM_LOSS_TYPE,
        huber_delta=DDM_HUBER_DELTA,
        opt_lr=DDM_OPT_LR,
        opt_betas=DDM_OPT_BETAS,
        opt_eps=DDM_OPT_EPS,
        opt_weight_decay=DDM_OPT_WEIGHT_DECAY,
        lr_scheduler=DDM_LR_SCHEDULER,
        ReduceLROnPlateau_mode=DDM_RLROP_MODE,
        ReduceLROnPlateau_factor=DDM_RLROP_FACTOR,
        ReduceLROnPlateau_patience=DDM_RLROP_PATIENCE,
        checkpoint=None,
        train_mode=True,
        latent_mean_std=latent_mean_std,
        pred_mode=DDM_PRED_MODE,
    )
    ddm.train(
        dataset_train=dataset_train,
        dataset_test=dataset_test,
        device=device,
        epochs=DDM_TRAIN_EPOCHS,
        save=False,
        save_intvl=1000,
        save_dir=["model_data", "model_checkpoints"],
        save_plots=False,
        plot_intvl=500,
        stats_intvl=DDM_STATS_INTERVAL,
        batch_train=DDM_BATCH_TRAIN,
        batch_test=DDM_BATCH_TEST,
        plot_images=3,
        plot_seed=0,
    )
    ddm.unet.eval()
    ddm.stats["latent_normalization"] = {
        "enabled": bool(latent_mean_std is not None),
        "mode": "standardize_z_target_and_z_init",
        "fit_on": "train target and train init AE latents",
        "eps": float(DDM_LATENT_STD_EPS),
        "mean": latent_mean_std[0].astype(np.float32) if latent_mean_std is not None else None,
        "std": latent_mean_std[1].astype(np.float32) if latent_mean_std is not None else None,
    }
    ddm.stats["pred_mode"] = DDM_PRED_MODE
    return ddm.unet, ddm.sampler, ddm.stats

#Train / Load DDM 
def train_or_load_ddm(
    bae_model: BAE,
    init_train_np: np.ndarray,
    target_train_np: np.ndarray,
    c_train_np: np.ndarray,
    alpha_train_np: np.ndarray,
    init_test_np: np.ndarray,
    target_test_np: np.ndarray,
    c_test_np: np.ndarray,
    alpha_test_np: np.ndarray,
    device: str,
    ae_loaded_from_checkpoint: bool,
):
    ensure_dir(DDM_CHECKPOINT_DIR)
    #load form checkpoint
    if LOADING_DDM and ae_loaded_from_checkpoint and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        ddm_stats = torch.load(DDM_STATS_PATH, map_location="cpu", weights_only=False)
        checkpoint_pred_mode = ddm_stats.get("pred_mode") if isinstance(ddm_stats, dict) else None
        if checkpoint_pred_mode == DDM_PRED_MODE:
            print(f"Loading DDM checkpoint: {DDM_STATE_PATH}")
            unet = build_unet().to(device)
            unet.load_state_dict(torch.load(DDM_STATE_PATH, map_location=device, weights_only=False))
            unet.eval()
            sampler = build_sampler()
            return unet, sampler, ddm_stats, True
        print(
            "Skipping DDM checkpoint load because pred_mode changed:",
            f"checkpoint={checkpoint_pred_mode!r}, current={DDM_PRED_MODE!r}.",
        )
    #no checkpoint available or not loading #train fresh 
    if LOADING_DDM and not ae_loaded_from_checkpoint:
        print("Skipping DDM checkpoint load because AE was freshly trained and the latent space changed.")
    else:
        print("Training DDM from scratch.")
    #fresh training    
    unet, sampler, ddm_stats = train_ddm(
        bae_model=bae_model,
        init_train_np=init_train_np,
        target_train_np=target_train_np,
        c_train_np=c_train_np,
        alpha_train_np=alpha_train_np,
        init_test_np=init_test_np,
        target_test_np=target_test_np,
        c_test_np=c_test_np,
        alpha_test_np=alpha_test_np,
        device=device,
    )
    torch.save(unet.state_dict(), DDM_STATE_PATH)
    torch.save(ddm_stats, DDM_STATS_PATH)
    return unet, sampler, ddm_stats, False

#evaluation of the AE 
def evaluate_bezier_autoencoder(bae_model, x_np, device: str, batch_size: int = 128):
    bae_model.eval()
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    point_l2_sum = 0.0
    n_items = 0
    xy_numel = 0
    shape_pairs = 0
    point_count = 0
    all_point_errors = []
    middle_point_l2_sum = 0.0
    middle_point_count = 0
    middle_point_errors = []
    middle_slope_l2_sum = 0.0
    middle_slope_count = 0
    middle_curvature_l2_sum = 0.0
    middle_curvature_count = 0
    tip_error_sum = 0.0
    tip_upper_1_error_sum = 0.0
    tip_lower_1_error_sum = 0.0
    tail_error_sum = 0.0
    tip_eval_count = 0
    tip_side_eval_count = 0

    def _gather_np_points(contour: np.ndarray, idx: np.ndarray) -> np.ndarray:
        batch_idx = np.arange(contour.shape[0])
        return contour[batch_idx, :, idx]

    with torch.no_grad():
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), batch_size):
            end = min(start + batch_size, len(x_np))
            x_batch_raw = np.asarray(x_np[start:end], dtype=np.float32).copy()
            x_batch_norm = torch.from_numpy(normalize_xy(x_batch_raw)).to(device)
            recon_xy_norm, _, _, _, _ = bae_model.forward(x_batch_norm)

            xy_mse_sum += F.mse_loss(recon_xy_norm, x_batch_norm, reduction="sum").item()
            xy_mae_sum += F.l1_loss(recon_xy_norm, x_batch_norm, reduction="sum").item()
            xy_numel += int(np.prod(x_batch_norm.shape))

            recon_xy = recon_xy_norm.detach().cpu().numpy().astype(np.float32)
            true_xy = x_batch_norm.detach().cpu().numpy().astype(np.float32)
            recon_xy[:, 0, :] = recon_xy[:, 0, :] / AE_X_SCALER[1] + AE_X_SCALER[0]
            recon_xy[:, 1, :] = recon_xy[:, 1, :] / AE_Y_SCALER[1] + AE_Y_SCALER[0]
            true_xy[:, 0, :] = true_xy[:, 0, :] / AE_X_SCALER[1] + AE_X_SCALER[0]
            true_xy[:, 1, :] = true_xy[:, 1, :] / AE_Y_SCALER[1] + AE_Y_SCALER[0]

            point_errors = np.linalg.norm(recon_xy - true_xy, axis=1)
            point_l2_sum += float(point_errors.sum())
            point_count += int(point_errors.size)
            all_point_errors.append(point_errors.reshape(-1))

            x_min = true_xy[:, 0, :].min(axis=1, keepdims=True)
            x_max = true_xy[:, 0, :].max(axis=1, keepdims=True)
            chord = np.maximum(x_max - x_min, 1e-8)
            x_norm = (true_xy[:, 0, :] - x_min) / chord
            middle_mask = (x_norm >= 0.2) & (x_norm <= 0.8)
            if np.any(middle_mask):
                middle_vals = point_errors[middle_mask]
                middle_point_l2_sum += float(middle_vals.sum())
                middle_point_count += int(middle_vals.size)
                middle_point_errors.append(middle_vals.reshape(-1))

            true_slope = np.diff(true_xy, axis=2)
            recon_slope = np.diff(recon_xy, axis=2)
            slope_errors = np.linalg.norm(recon_slope - true_slope, axis=1)
            slope_x_norm = 0.5 * (x_norm[:, 1:] + x_norm[:, :-1])
            middle_slope_mask = (slope_x_norm >= 0.2) & (slope_x_norm <= 0.8)
            if np.any(middle_slope_mask):
                middle_slope_vals = slope_errors[middle_slope_mask]
                middle_slope_l2_sum += float(middle_slope_vals.sum())
                middle_slope_count += int(middle_slope_vals.size)

            true_curvature = true_xy[:, :, 2:] - 2.0 * true_xy[:, :, 1:-1] + true_xy[:, :, :-2]
            recon_curvature = recon_xy[:, :, 2:] - 2.0 * recon_xy[:, :, 1:-1] + recon_xy[:, :, :-2]
            curvature_errors = np.linalg.norm(recon_curvature - true_curvature, axis=1)
            curvature_x_norm = x_norm[:, 1:-1]
            middle_curvature_mask = (curvature_x_norm >= 0.2) & (curvature_x_norm <= 0.8)
            if np.any(middle_curvature_mask):
                middle_curvature_vals = curvature_errors[middle_curvature_mask]
                middle_curvature_l2_sum += float(middle_curvature_vals.sum())
                middle_curvature_count += int(middle_curvature_vals.size)

            tip_idx = np.argmin(true_xy[:, 0, :], axis=1)
            recon_tip = _gather_np_points(recon_xy, tip_idx)
            true_tip = _gather_np_points(true_xy, tip_idx)
            tip_error_sum += float(np.linalg.norm(recon_tip - true_tip, axis=1).sum())
            tail_idx = np.argmax(true_xy[:, 0, :], axis=1)
            recon_tail = _gather_np_points(recon_xy, tail_idx)
            true_tail = _gather_np_points(true_xy, tail_idx)
            tail_error_sum += float(np.linalg.norm(recon_tail - true_tail, axis=1).sum())
            tip_eval_count += int(true_xy.shape[0])

            if hasattr(bae_model, "_build_hard_contour_landmarks"):
                true_xy_t = torch.from_numpy(true_xy).to(device)
                landmarks = bae_model._build_hard_contour_landmarks(true_xy_t)
                upper_true = landmarks["upper_point_1"].detach().cpu().numpy().astype(np.float32)[:, :, 0]
                lower_true = landmarks["lower_point_1"].detach().cpu().numpy().astype(np.float32)[:, :, 0]
                recon_points = np.transpose(recon_xy, (0, 2, 1))
                upper_dist = np.linalg.norm(recon_points - upper_true[:, None, :], axis=2)
                lower_dist = np.linalg.norm(recon_points - lower_true[:, None, :], axis=2)
                tip_upper_1_error_sum += float(upper_dist.min(axis=1).sum())
                tip_lower_1_error_sum += float(lower_dist.min(axis=1).sum())
                tip_side_eval_count += int(true_xy.shape[0])

            recon_np_raw = recon_xy.astype(np.float32)
            true_np_raw = true_xy.astype(np.float32)
            recon_np = []
            true_np = []
            for i in range(recon_np_raw.shape[0]):
                recon_loop = canonicalize_airfoil_loop(recon_np_raw[i])
                true_loop = canonicalize_airfoil_loop(true_np_raw[i])
                recon_candidate = recon_loop if recon_loop is not None else recon_np_raw[i]
                true_candidate = true_loop if true_loop is not None else true_np_raw[i]
                if recon_candidate.shape != true_candidate.shape:
                    recon_candidate = recon_np_raw[i]
                    true_candidate = true_np_raw[i]
                recon_renorm = renorm_airfoil(recon_candidate)
                true_renorm = renorm_airfoil(true_candidate)
                recon_np.append(recon_renorm if recon_renorm is not None else recon_candidate)
                true_np.append(true_renorm if true_renorm is not None else true_candidate)
            if recon_np:
                recon_np = np.stack(recon_np, axis=0).astype(np.float32)
                true_np = np.stack(true_np, axis=0).astype(np.float32)
                for j in range(recon_np.shape[0]):
                    shape_dist = shape_distance(recon_np[j], true_np[j])
                    if shape_dist is not None:
                        shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
                        shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
                        shape_pairs += shape_dist["numel"]
            n_items += int(x_batch_norm.shape[0])
        try:
            bae_model.change_auto_batch(False)
        except Exception:
            pass

    all_point_errors_flat = np.concatenate(all_point_errors, axis=0) if all_point_errors else np.empty((0,), dtype=np.float32)
    middle_point_errors_flat = np.concatenate(middle_point_errors, axis=0) if middle_point_errors else np.empty((0,), dtype=np.float32)

    return {
        "xy_recon_mse": float(xy_mse_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "xy_recon_mae": float(xy_mae_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "shape_recon_mse": float(shape_mse_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "shape_recon_mae": float(shape_mae_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "point_error_mean_l2": float(point_l2_sum / point_count) if point_count > 0 else float("nan"),
        "point_error_p95_l2": float(np.percentile(all_point_errors_flat, 95)) if all_point_errors_flat.size > 0 else float("nan"),
        "point_error_max_l2": float(all_point_errors_flat.max()) if all_point_errors_flat.size > 0 else float("nan"),
        "middle_band_point_error_mean_l2": float(middle_point_l2_sum / middle_point_count) if middle_point_count > 0 else float("nan"),
        "middle_band_point_error_p95_l2": float(np.percentile(middle_point_errors_flat, 95)) if middle_point_errors_flat.size > 0 else float("nan"),
        "middle_band_point_error_max_l2": float(middle_point_errors_flat.max()) if middle_point_errors_flat.size > 0 else float("nan"),
        "middle_band_slope_error_mean_l2": float(middle_slope_l2_sum / middle_slope_count) if middle_slope_count > 0 else float("nan"),
        "middle_band_curvature_error_mean_l2": float(middle_curvature_l2_sum / middle_curvature_count) if middle_curvature_count > 0 else float("nan"),
        "tip_error_l2": float(tip_error_sum / tip_eval_count) if tip_eval_count > 0 else float("nan"),
        "tail_error_l2": float(tail_error_sum / tip_eval_count) if tip_eval_count > 0 else float("nan"),
        "tip_upper_1_error_l2": float(tip_upper_1_error_sum / tip_side_eval_count) if tip_side_eval_count > 0 else float("nan"),
        "tip_lower_1_error_l2": float(tip_lower_1_error_sum / tip_side_eval_count) if tip_side_eval_count > 0 else float("nan"),
        "n_test": int(n_items),
    }


def main(prepared):

    #directory
    script_path = Path(__file__).resolve()
    local_root = script_path.parent
    output_dir = ensure_dir(Path(OUTPUT_DIR) if OUTPUT_DIR else local_root / "outputs" / "frac100")
    plot_dir = ensure_dir(output_dir / "plots")
    bezier_test_plot_dir = ensure_dir(plot_dir / "bezier_test")
    metrics_dir = ensure_dir(output_dir / "metrics")
    csv_dir = ensure_dir(metrics_dir / "csv")
    #logging
    log_path = output_dir / "run.log"
    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        set_seed(SEED)
        if DEVICE == "cpu":
            device = "cpu"
        elif DEVICE == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested cuda for model_a, but CUDA is not available.")
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        recovered_alpha = None
        if "alpha_train_np" not in prepared and "aoa_train_np" not in prepared:
            recovered_alpha = _recover_alpha_arrays_from_data_dir()


        init_airfoils_train_np, target_airfoils_train_np, c_train_np, alpha_train_np, alpha_init_train_np = subset_fraction(
            _prepared_get(prepared, "init_airfoils_train_np"),
            _prepared_get(prepared, "target_airfoils_train_np"),
            _prepared_get(prepared, "c_train_np"),
            _prepared_get(recovered_alpha or prepared, "alpha_train_np", "aoa_train_np"),
            _prepared_get(prepared, "alpha_init_train_np"),
        )
        all_airfoils_train_np = _prepared_get(prepared, "all_airfoils_train_np")
        all_airfoils_test_np = _prepared_get(prepared, "all_airfoils_test_np")

        init_airfoils_val_np = _prepared_get(prepared, "init_airfoils_val_np")
        target_airfoils_val_np = _prepared_get(prepared, "target_airfoils_val_np")
        c_val_np = _prepared_get(prepared, "c_val_np")
        alpha_val_np = _prepared_get(prepared, "alpha_val_np")
        alpha_init_val_np = _prepared_get(prepared, "alpha_init_val_np")
        init_airfoils_test_np = _prepared_get(prepared, "init_airfoils_test_np")
        target_airfoils_test_np = _prepared_get(prepared, "target_airfoils_test_np")
        c_test_np = _prepared_get(prepared, "c_test_np")
        alpha_test_np = _prepared_get(recovered_alpha or prepared, "alpha_test_np", "aoa_test_np")
        alpha_init_test_np = _prepared_get(prepared, "alpha_init_test_np")

        #autoencoder gets trained or loaded
        bae_model = build_ae()
        bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(
            bae_model,
            all_airfoils_train_np,
            all_airfoils_test_np,
            device=device,
        )

        #ddm gets trained or loaded
        unet, sampler, ddm_stats, ddm_loaded_from_checkpoint = train_or_load_ddm(
            bae_model=bae_model,
            init_train_np=init_airfoils_train_np,
            target_train_np=target_airfoils_train_np,
            c_train_np=c_train_np,
            alpha_train_np=alpha_train_np,
            init_test_np=init_airfoils_test_np,
            target_test_np=target_airfoils_test_np,
            c_test_np=c_test_np,
            alpha_test_np=alpha_test_np,
            device=device,
            ae_loaded_from_checkpoint=ae_loaded_from_checkpoint,
        )

        print("[aoa-head] training separate AoA diffusion head (geometry DDM unchanged)")
        z_init_train_for_aoa = encode_airfoils(bae_model, init_airfoils_train_np, device=device)
        z_init_val_for_aoa = encode_airfoils(bae_model, init_airfoils_val_np, device=device)
        z_init_test_for_aoa = encode_airfoils(bae_model, init_airfoils_test_np, device=device)
        aoa_ckpt, aoa_head_metrics = train_aoa_head(
            z_train=z_init_train_for_aoa,
            c_train=c_train_np,
            alpha_init_train=alpha_init_train_np,
            alpha_final_train=alpha_train_np,
            z_val=z_init_val_for_aoa,
            c_val=c_val_np,
            alpha_init_val=alpha_init_val_np,
            alpha_final_val=alpha_val_np,
            z_test=z_init_test_for_aoa,
            c_test=c_test_np,
            alpha_init_test=alpha_init_test_np,
            alpha_final_test=alpha_test_np,
            device=device,
            seed=SEED,
        )
        ensure_dir(DDM_CHECKPOINT_DIR)
        torch.save(aoa_ckpt, AOA_HEAD_PATH)
        aoa_test_pred_final_np = np.asarray(
            aoa_ckpt.get("test_pred_final", alpha_test_np.reshape(-1)),
            dtype=np.float32,
        ).reshape(-1)
        print(f"[aoa-head] final alpha mae={aoa_head_metrics['final_aoa_mae']:.3f} "
              f"rmse={aoa_head_metrics['final_aoa_rmse']:.3f} "
              f"bias={aoa_head_metrics['final_aoa_bias']:+.3f} "
              f"corr={aoa_head_metrics['final_aoa_corr']:.3f}")

        #scale the conditions for the test set
        c_test_scaled_np = normalize_with_stats(np.asarray(c_test_np, dtype=np.float32), PARAMS_MEAN_STD)
        alpha_test_scaled_np = normalize_with_stats(np.asarray(alpha_test_np, dtype=np.float32), AOAS_MEAN_STD)
        alpha_test_true_np = np.asarray(alpha_test_np, dtype=np.float32)

        #test the AE reconstructions and save metrics and plots
        ae_test_metrics = evaluate_bezier_autoencoder(bae_model, all_airfoils_test_np, device=device)

        # AE-Floor auf den gemeinsamen Testcases (target + init) — fairer DDM-Index
        print(f"[metrics] evaluating AE floor on {len(target_airfoils_test_np)} target (final) test airfoils …")
        ae_floor_target_metrics = evaluate_bezier_autoencoder(bae_model, target_airfoils_test_np, device=device)
        print(f"[metrics] evaluating AE floor on {len(init_airfoils_test_np)} init test airfoils …")
        ae_floor_init_metrics   = evaluate_bezier_autoencoder(bae_model, init_airfoils_test_np,   device=device)
        _a_floor_mse  = ae_floor_target_metrics.get("xy_recon_mse", float("nan"))
        _a_floor_rmse = float(_a_floor_mse ** 0.5) if _a_floor_mse == _a_floor_mse else float("nan")
        print(f"[AE-Floor model_a] target recon rmse={_a_floor_rmse:.5f}")
        ae_train_loss = as_list(ae_stats.get("train_loss", []))
        ae_test_loss = as_list(ae_stats.get("test_loss", []))
        ae_test_epochs = list(range(len(ae_test_loss)))
        ae_train_epochs = list(range(len(ae_train_loss)))
        save_loss_csv(csv_dir / "train_loss_ae.csv", ae_train_epochs, ae_train_loss)
        save_loss_csv(csv_dir / "test_loss_ae.csv", ae_test_epochs, ae_test_loss)

        train_test_loss_plot(
            csv_dir / "train_loss_ae.csv",
            csv_dir / "test_loss_ae.csv",
            metrics_dir / "train_test_loss_plot_ae.png",
            title="AE Train vs Test Loss",
            y_max=0.01,
        )
        smooth_train_test_loss_plot(
            csv_dir / "train_loss_ae.csv",
            csv_dir / "test_loss_ae.csv",
            metrics_dir / "train_test_loss_plot_ae_smooth.png",
            title="AE Smoothed Train vs Test Loss",
            y_max=0.01,
            window=200,
        )

        ae_plateau = plateau_summary(ae_train_epochs, ae_train_loss, smooth_window=200, future_window=200)

        ae_history_meta = {
            "trained_from_scratch": not ae_loaded_from_checkpoint,
            "ae_epochs": AE_EPOCHS,
            "ae_batch_size": AE_BATCH_SIZE,
            "cp_layers": AE_CP_LAYERS,
            "w_layers": AE_W_LAYERS,
            "loaded_from_checkpoint": ae_loaded_from_checkpoint,
            "train_loss_csv": "csv/train_loss_ae.csv",
            "test_loss_csv": "csv/test_loss_ae.csv",
        }

        #test the DDM and save metrics and plots
        latent_mean_std = latent_mean_std_from_ddm_stats(ddm_stats)
        test_dataset = TensorDataset(
            torch.from_numpy(np.asarray(init_airfoils_test_np, dtype=np.float32)),
            torch.from_numpy(np.asarray(target_airfoils_test_np, dtype=np.float32)),
            torch.from_numpy(np.asarray(c_test_scaled_np, dtype=np.float32)),
            torch.from_numpy(np.asarray(alpha_test_scaled_np, dtype=np.float32).reshape(-1, 1)),
            torch.from_numpy(np.asarray(alpha_test_true_np, dtype=np.float32).reshape(-1, 1)),
        )
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        case_nums_test_np = prepared.get("case_nums_test_np")
        generation_case_indices = np.arange(len(test_dataset), dtype=np.int64) #which cases
        generation_case_nums = None #amount of cases
        generation_sample_source = "full model_a test set"
        #only take the one model b will as well to compare fairly. 
        if case_nums_test_np is not None:
            generation_case_indices, generation_case_nums = common_model_a_b_test_indices(case_nums_test_np)
            generation_sample_source = "common case_num intersection with model_b test_trajectory"
            print(
                f"Generation metrics use {len(generation_case_indices)} common Model-B test cases "
                f"out of {len(test_dataset)} Model-A test cases."
            )

        #Evaluation metrics and plotting for DDM ----------------------------------------------------------------------------------------------    
        history = {
            "train_loss": ddm_stats["train_loss"].tolist() if isinstance(ddm_stats["train_loss"], np.ndarray) else list(ddm_stats["train_loss"]),
            "test_loss": ddm_stats["test_loss"].tolist() if isinstance(ddm_stats["test_loss"], np.ndarray) else list(ddm_stats["test_loss"]),
            "train_loss_epoch": ddm_stats["train_loss_epoch"].tolist() if isinstance(ddm_stats["train_loss_epoch"], np.ndarray) else list(ddm_stats["train_loss_epoch"]),
            "test_loss_epoch": ddm_stats["test_loss_epoch"].tolist() if isinstance(ddm_stats["test_loss_epoch"], np.ndarray) else list(ddm_stats["test_loss_epoch"]),
        }
        save_loss_csv(csv_dir / "train_loss_ddm.csv", history["train_loss_epoch"], history["train_loss"])
        save_loss_csv(csv_dir / "test_loss_ddm.csv", history["test_loss_epoch"], history["test_loss"])
        train_test_loss_plot(
            csv_dir / "train_loss_ddm.csv",
            csv_dir / "test_loss_ddm.csv",
            metrics_dir / "train_test_loss_plot_ddm.png",
            title="DDM Train vs Test Loss",
        )
        train_loss_plot(
            csv_dir / "train_loss_ddm.csv",
            metrics_dir / "train_loss_plot_ddm.png",
            title="DDM Train Loss",
            y_max=0.1,
        )
        smooth_train_test_loss_plot(
            csv_dir / "train_loss_ddm.csv",
            csv_dir / "test_loss_ddm.csv",
            metrics_dir / "train_test_loss_plot_ddm_smooth.png",
            title="DDM Smoothed Train vs Test Loss",
            y_max=0.1,
            window=200,
        )
        ddm_plateau = plateau_summary(history["train_loss_epoch"], history["train_loss"], smooth_window=200, future_window=200)
        pd.DataFrame(history).to_csv(csv_dir / "training_history_a_new.csv", index=False)

        test_metrics = test_evaluation_latent_new(
            unet=unet,
            sampler=sampler,
            bae_model=bae_model,
            test_loader=test_loader,
            device=device,
            weights=DDM_WEIGHTS,
            apply_reg=DDM_APPLY_REG,
            reg_factor=DDM_REG_FACTOR,
            reg_exp=DDM_REG_EXP,
            punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
            loss_type=DDM_LOSS_TYPE,
            huber_delta=DDM_HUBER_DELTA,
            latent_mean_std=latent_mean_std,
            pred_mode=DDM_PRED_MODE,
        )
        test_metrics["latent_and_aoa_mse_loss"] = float(test_metrics["test_total_loss"])
        test_metrics["latent_mse_loss"] = float(test_metrics["test_latent_noise_loss"])
        test_metrics["aoa_mse_loss"] = float(test_metrics["test_aoa_noise_loss"])
        set_seed(GENERATION_METRIC_SEED)
        block_a_metrics, airfoil_stats_df = evaluate_generation(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            init_xy_np=init_airfoils_test_np[generation_case_indices],
            target_xy_np=target_airfoils_test_np[generation_case_indices],
            c_np=c_test_np[generation_case_indices],
            alpha_true_np=alpha_test_np[generation_case_indices],
            device=device,
            case_nums_np=generation_case_nums,
            alpha_pred_override_np=aoa_test_pred_final_np[generation_case_indices],
            latent_mean_std=latent_mean_std,
        )
        block_a_metrics["sample_source"] = generation_sample_source
        block_a_metrics["generation_metric_seed"] = int(GENERATION_METRIC_SEED)
        block_a_metrics["model_a_total_test_cases"] = int(len(test_dataset))
        block_a_metrics["model_b_common_test_cases"] = (
            int(len(generation_case_indices)) if generation_case_nums is not None else None
        )
        block_a_metrics["aoa_values_source"] = "separate AoA diffusion head; geometry plot/sampling still uses fixed true AoA conditioning"
        for src, dst in (
            ("final_aoa_mae", "aoa_mae"),
            ("final_aoa_rmse", "aoa_rmse"),
            ("final_aoa_bias", "aoa_bias"),
            ("final_aoa_true_mean", "aoa_true_mean"),
            ("final_aoa_true_std", "aoa_true_std"),
            ("final_aoa_pred_mean", "aoa_pred_mean"),
            ("final_aoa_pred_std", "aoa_pred_std"),
            ("final_aoa_corr", "aoa_corr"),
        ):
            block_a_metrics[dst] = aoa_head_metrics[src]
        block_a_metrics["aoa_note"] = (
            "AoA from separate scalar diffusion head: directly samples alpha_final from "
            "z_init + conditions + alpha_init; "
            "geometry DDM uses DDM_WEIGHTS=(1,0), so AoA loss does not train geometry."
        )
        airfoil_stats_df.to_csv(csv_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)
        airfoil_stats_df.sort_values("xy_mse", ascending=False).to_csv(
            csv_dir / "block_a_xy_mse_outliers_a_new.csv",
            index=False,
        )

        ae_summary = {
            "xy_recon_mse": ae_test_metrics["xy_recon_mse"],
            "xy_recon_mae": ae_test_metrics["xy_recon_mae"],
            "shape_recon_mse": ae_test_metrics["shape_recon_mse"],
            "shape_recon_mae": ae_test_metrics["shape_recon_mae"],
            "n_test": ae_test_metrics["n_test"],
            "plateau": plateau_summary(ae_train_epochs, ae_train_loss, smooth_window=200, future_window=200),
        }
        ddm_summary = {
            "target_xy_vs_recon_xy": {
                "metric_definition": "direct renorm_airfoil(generated_raw) vs renorm_airfoil(target_raw), same point order",
                "xy_mse": block_a_metrics["xy_mse"],
                "xy_mae": block_a_metrics["xy_mae"],
                "xy_rmse": block_a_metrics["xy_rmse"],
            },
            "latent_mse": {
                "latent_and_aoa_mse_loss": test_metrics["latent_and_aoa_mse_loss"],
                "latent_mse_loss": test_metrics["latent_mse_loss"],
                "aoa_mse_loss": test_metrics["aoa_mse_loss"],
            },
            "aoa": {
                "aoa_mae": block_a_metrics["aoa_mae"],
                "aoa_rmse": block_a_metrics["aoa_rmse"],
                "aoa_bias": block_a_metrics["aoa_bias"],
                "aoa_true_mean": block_a_metrics["aoa_true_mean"],
                "aoa_true_std": block_a_metrics["aoa_true_std"],
                "aoa_pred_mean": block_a_metrics["aoa_pred_mean"],
                "aoa_pred_std": block_a_metrics["aoa_pred_std"],
                "aoa_corr": block_a_metrics["aoa_corr"],
                "aoa_head_metrics": aoa_head_metrics,
            },
            "geometry": {
                "contour_extraction_success_rate": block_a_metrics["contour_extraction_success_rate"],
                "airfoil_statistics_generated_vs_true": block_a_metrics["airfoil_statistics_generated_vs_true"],
            },
            "plateau": ddm_plateau,
        }
        save_metrics_summary_csv(csv_dir / "metrics_summary.csv", ae_summary, ddm_summary)
        metrics_summary = {
            "AE": {
                "test_metrics": ae_test_metrics,
                "plateau": ae_plateau,
                "history": ae_history_meta,
            },
            "AE_floor": {
                "description": (
                    "AE reconstruction on target/init test-split airfoils only "
                    f"(n_target={len(target_airfoils_test_np)}, n_init={len(init_airfoils_test_np)}). "
                    "Use ae_floor_target_xy_recon_rmse as the fair lower bound for DDM generation."
                ),
                "ae_floor_target_n":            len(target_airfoils_test_np),
                "ae_floor_target_xy_recon_mse":  ae_floor_target_metrics.get("xy_recon_mse"),
                "ae_floor_target_xy_recon_rmse": _a_floor_rmse,
                "ae_floor_target_xy_recon_mae":  ae_floor_target_metrics.get("xy_recon_mae"),
                "ae_floor_init_n":               len(init_airfoils_test_np),
                "ae_floor_init_xy_recon_mse":    ae_floor_init_metrics.get("xy_recon_mse"),
                "ae_floor_init_xy_recon_rmse":   float(ae_floor_init_metrics.get("xy_recon_mse", float("nan")) ** 0.5),
                "note": (
                    "Global AE test uses all_airfoils_test_np (includes intermediate shapes); "
                    "this floor uses only the direct input/output pairs of model_a's task."
                ),
            },
            "DDM": {
                "test_noise_metrics": test_metrics,
                "generation_metrics": block_a_metrics,
                "plateau": ddm_plateau,
                "history": {
                    "train_loss_csv": "csv/train_loss_ddm.csv",
                    "test_loss_csv": "csv/test_loss_ddm.csv",
                    "training_history_csv": "csv/training_history_a_new.csv",
                    "airfoil_statistics_per_sample_csv": "csv/block_a_airfoil_statistics_per_sample_a_new.csv",
                    "latent_normalization": ddm_stats.get("latent_normalization", None),
                },
            },
        }
        save_json(metrics_summary, metrics_dir / "metrics_summary.json")
        save_json(
            format_metrics_for_readability(metrics_summary),
            metrics_dir / "metrics_summary_readable.json",
        )

        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        save_json(
            {
                "trained_from_scratch": not (ae_loaded_from_checkpoint and ddm_loaded_from_checkpoint),
                "ae_loaded_from_checkpoint": ae_loaded_from_checkpoint,
                "ddm_loaded_from_checkpoint": ddm_loaded_from_checkpoint,
                "data_root": str(DATA_DIR) if DATA_DIR else None,
                "conditioning_columns": ["mach", "reynolds", "cl_target", "min_area"],
                "min_area_definition": "area_target * area_initial",
                "aoa_target_column": "alpha",
                "ae_match_source": "checkpoint architecture + supervisor settings",
                "ddm_match_source": "checkpoint normalization values + ddm_baseline config",
                "ddm_latent_standardization": ddm_stats.get("latent_normalization", None),
            },
            output_dir / "run_summary.json",
        )

        if SAVE_DIFFUSION_PLOTS:
            plot_bezier_autoencoder_reconstructions(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="bezier_ae_reconstructions_a_new.png",
                seed=SEED,
            )
            plot_bezier_test_samples(
                x_batch=target_airfoils_test_np,
                plot_dir=bezier_test_plot_dir,
                n_samples=5,
                seed=SEED,
                prefix="target_bezier_test_a_new",
            )
            plot_bezier_control_points_only(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="target_xy_control_points_only_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 119, 42, 12],
            )
            plot_bezier_target_control_points(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="target_xy_with_learned_control_points_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 119, 42, 12],
            )
            plot_true_vs_generated_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                alpha_true_test=alpha_test_true_np.reshape(-1),
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                alpha_stats=AOAS_MEAN_STD,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="true_vs_generated_bezier_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 52, 119, 42],
                alpha_generated_test=aoa_test_pred_final_np,
                latent_mean_std=latent_mean_std_from_ddm_stats(ddm_stats),
            )
            plot_tip_diagnostic_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                alpha_true_test=alpha_test_true_np.reshape(-1),
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                alpha_stats=AOAS_MEAN_STD,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="tip_diagnostic_bezier_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 52, 119, 42],
                latent_mean_std=latent_mean_std_from_ddm_stats(ddm_stats),
            )
            plot_bezier_chain_comparison_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="bezier_latent_chain_a_new.png",
                idx=min(108, len(init_airfoils_test_np) - 1),
                latent_mean_std=latent_mean_std_from_ddm_stats(ddm_stats),
                alpha_true=float(alpha_test_true_np.reshape(-1)[min(108, len(init_airfoils_test_np) - 1)]),
                alpha_stats=AOAS_MEAN_STD,
            )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
