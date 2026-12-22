import os
from pathlib import Path

import numpy as np
import pandas as pd

try:
    if __package__:
        from . import model
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model


fractions = [100]
REPO_ROOT = Path(__file__).resolve().parents[1]
local_root = Path(__file__).resolve().parent


data_dir_a = Path(os.environ.get("AIRFOIL_DATA_DIR", REPO_ROOT / "data" / "biased_data"))
output_root_a = local_root / "outputs"

batch_size = 32
seed = 42


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def build_model_a_pairs(df_split, airfoils_split, split_name: str):
    df_split = df_split.reset_index(drop=True).copy()
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32)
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

    if pair_rows.empty:
        raise RuntimeError(f"No Model A pairs found in split '{split_name}'.")

    init_idx = pair_rows["_row_idx_init"].to_numpy(dtype=np.int64)
    final_idx = pair_rows["_row_idx_final"].to_numpy(dtype=np.int64)
    init_airfoils_np = airfoils_np[init_idx]
    target_airfoils_np = airfoils_np[final_idx]
    area_initial = np.asarray([calc_polygon_area(init_airfoils_np[i]) for i in range(len(init_airfoils_np))], dtype=np.float32)
    area_target_ratio = df_split.loc[final_idx, "area_target"].to_numpy(dtype=np.float32)
    min_area = (area_target_ratio * area_initial).astype(np.float32)
    conditions_np = np.column_stack(
        [
            df_split.loc[final_idx, "mach"].to_numpy(dtype=np.float32),
            df_split.loc[final_idx, "reynolds"].to_numpy(dtype=np.float32),
            df_split.loc[final_idx, "cl_target"].to_numpy(dtype=np.float32),
            min_area,
        ]
    ).astype(np.float32)

    return {
        "init_airfoils_np": init_airfoils_np,
        "target_airfoils_np": target_airfoils_np,
        "conditions_np": conditions_np,
        "alpha_np": df_split.loc[final_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "alpha_init_np": df_split.loc[init_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "area_initial_np": area_initial,
        "min_area_np": min_area,
        "pair_case_nums": pair_rows["case_num"].to_numpy(dtype=np.int64),
        "num_pairs": int(len(pair_rows)),
    }


def prepare_data_a():
    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_a / "train_test_val_airfoils.pkl")

    train_pairs = build_model_a_pairs(df_train, airfoils_train, "train")
    val_pairs = build_model_a_pairs(df_val, airfoils_val, "val")
    test_pairs = build_model_a_pairs(df_test, airfoils_test, "test")

    init_airfoils_train_np = train_pairs["init_airfoils_np"]
    target_airfoils_train_np = train_pairs["target_airfoils_np"]
    init_airfoils_val_np = val_pairs["init_airfoils_np"]
    target_airfoils_val_np = val_pairs["target_airfoils_np"]
    init_airfoils_test_np = test_pairs["init_airfoils_np"]
    target_airfoils_test_np = test_pairs["target_airfoils_np"]

    return {
        "all_airfoils_train_np": np.asarray(airfoils_train, dtype=np.float32),
        "all_airfoils_val_np": np.asarray(airfoils_val, dtype=np.float32),
        "all_airfoils_test_np": np.asarray(airfoils_test, dtype=np.float32),
        "init_airfoils_train_np": init_airfoils_train_np,
        "target_airfoils_train_np": target_airfoils_train_np,
        "init_airfoils_val_np": init_airfoils_val_np,
        "target_airfoils_val_np": target_airfoils_val_np,
        "init_airfoils_test_np": init_airfoils_test_np,
        "target_airfoils_test_np": target_airfoils_test_np,
        "c_train_np": train_pairs["conditions_np"],
        "c_val_np": val_pairs["conditions_np"],
        "c_test_np": test_pairs["conditions_np"],
        "alpha_train_np": train_pairs["alpha_np"],
        "alpha_val_np": val_pairs["alpha_np"],
        "alpha_test_np": test_pairs["alpha_np"],
        "alpha_init_train_np": train_pairs["alpha_init_np"],
        "alpha_init_val_np": val_pairs["alpha_init_np"],
        "alpha_init_test_np": test_pairs["alpha_init_np"],
        "area_initial_train_np": train_pairs["area_initial_np"],
        "area_initial_val_np": val_pairs["area_initial_np"],
        "area_initial_test_np": test_pairs["area_initial_np"],
        "min_area_train_np": train_pairs["min_area_np"],
        "min_area_val_np": val_pairs["min_area_np"],
        "min_area_test_np": test_pairs["min_area_np"],
        "case_nums_train_np": train_pairs["pair_case_nums"],
        "case_nums_val_np": val_pairs["pair_case_nums"],
        "case_nums_test_np": test_pairs["pair_case_nums"],
    }


def main():
    prepared_a = prepare_data_a()
    for fraction in fractions:
        print(f"\nRunning model_a fraction {fraction}%")
        model.DATA_DIR = str(data_dir_a)
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(output_root_a / f"model_a_frac{fraction}")
        model.LOADING_AE = True
        model.LOADING_DDM = False
        model.SEED = seed
        model.BATCH_SIZE = batch_size
        model.main(prepared_a)
        print(f"model_a output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
