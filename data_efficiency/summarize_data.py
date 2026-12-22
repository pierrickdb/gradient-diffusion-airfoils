from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_DIR_CANDIDATES = [Path(os.environ.get("AIRFOIL_DATA_DIR", REPO_ROOT / "data" / "biased_data"))]


def resolve_data_dir(data_dir: str | None = None) -> Path:
    candidates = [Path(data_dir)] if data_dir else DEFAULT_DATA_DIR_CANDIDATES
    for candidate in candidates:
        if (candidate / "train_test_val.pkl").exists() and (candidate / "train_test_val_airfoils.pkl").exists():
            return candidate
    checked = "\n  - ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find train/test/val pickles. Checked:\n  - {checked}")


def _shape(value: Any) -> list[int] | None:
    shape = getattr(value, "shape", None)
    return [int(x) for x in shape] if shape is not None else None


def summarize_split(name: str, df: Any, airfoils: Any) -> dict[str, Any]:
    import pandas as pd

    case_nums = df["case_num"] if "case_num" in df.columns else pd.Series(dtype="int64")
    unique_case_nums = case_nums.dropna().astype(int).unique()
    summary: dict[str, Any] = {
        "split": name,
        "rows": int(len(df)),
        "unique_case_nums": int(len(unique_case_nums)),
        "airfoil_entries": int(len(airfoils)) if hasattr(airfoils, "__len__") else None,
        "airfoil_shape": _shape(airfoils),
    }
    if len(unique_case_nums):
        rows_per_case = case_nums.value_counts()
        summary.update(
            {
                "case_num_min": int(min(unique_case_nums)),
                "case_num_max": int(max(unique_case_nums)),
                "rows_per_case_min": int(rows_per_case.min()),
                "rows_per_case_median": float(rows_per_case.median()),
                "rows_per_case_max": int(rows_per_case.max()),
            }
        )
    if "slice_num" in df.columns:
        summary.update(
            {
                "slice_num_min": int(df["slice_num"].min()) if len(df) else None,
                "slice_num_max": int(df["slice_num"].max()) if len(df) else None,
            }
        )
    if "initial" in df.columns:
        summary["initial_rows"] = int(df["initial"].sum())
    if "final" in df.columns:
        summary["final_rows"] = int(df["final"].sum())
    return summary


def load_and_summarize(data_dir: Path) -> list[dict[str, Any]]:
    import pandas as pd

    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    return [
        summarize_split("train", df_train, airfoils_train),
        summarize_split("test", df_test, airfoils_test),
        summarize_split("val", df_val, airfoils_val),
    ]


def print_summary(data_dir: Path, rows: list[dict[str, Any]]) -> None:
    print(f"data_dir: {data_dir}")
    print("split      rows  case_nums  airfoils  rows/case[min,med,max]  initial  final")
    print("-" * 82)
    for row in rows:
        rpc = (
            f"{row.get('rows_per_case_min', '-')},"
            f"{row.get('rows_per_case_median', '-')},"
            f"{row.get('rows_per_case_max', '-')}"
        )
        print(
            f"{row['split']:<6}"
            f"{row['rows']:>9}"
            f"{row['unique_case_nums']:>11}"
            f"{str(row['airfoil_entries']):>10}"
            f"{rpc:>24}"
            f"{str(row.get('initial_rows', '-')):>9}"
            f"{str(row.get('final_rows', '-')):>7}"
        )
    total_cases = sum(int(row["unique_case_nums"]) for row in rows)
    total_rows = sum(int(row["rows"]) for row in rows)
    total_airfoils = sum(int(row["airfoil_entries"] or 0) for row in rows)
    print("-" * 82)
    print(f"total {total_rows:>9}{total_cases:>11}{total_airfoils:>10}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print case_num and airfoil counts for data-efficiency setup.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    rows = load_and_summarize(data_dir)
    if args.json:
        print(json.dumps({"data_dir": str(data_dir), "splits": rows}, indent=2))
    else:
        print_summary(data_dir, rows)


if __name__ == "__main__":
    main()
