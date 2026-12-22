from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"
RUNS_DIR = DEFAULT_OUTPUT_DIR / "runs"
GRADIENT_OUTPUT_DIRS = [
    SCRIPT_DIR.parent / "model_b" / "outputs",
]

# ── Model display configuration ────────────────────────────────────────────────
# Model A = direct inverse design.
# Gradient Diffusion = trajectory step design / data amplification model.
MODEL_LABELS = {
    "model_a": "Model A (Direct)",
    "model_b": "Model B (Trajectory)",
    "gradient_diffusion_model": "Gradient Diffusion",
    "gradient_diffusion_model_unclipped": "Gradient Diffusion (clip=0.0)",
    "gradient_diffusion_model_clipped": "Gradient Diffusion (clip=0.075)",
}
MODEL_STYLES = {
    "model_a": {"color": "#ff7f0e", "marker": "o"},   # orange / circle
    "model_b": {"color": "#1f77b4", "marker": "s"},   # blue   / square
    "gradient_diffusion_model": {"color": "#9467bd", "marker": "s"},
    "gradient_diffusion_model_unclipped": {"color": "#9467bd", "marker": "s"},
    "gradient_diffusion_model_clipped": {"color": "#e377c2", "marker": "D"},
}

GRADIENT_DDM_VARIANTS = (
    "x0_progress_logmag_bwd2grad_wavy_dir150_early075",
    "x0_progress_logmag",
    "x0_progress",
)
PREFERRED_GRADIENT_DDM_VARIANT = GRADIENT_DDM_VARIANTS[0]


# ── Metric extraction helpers ───────────────────────────────────────────────────

def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get_nested(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _read_rollout_clip_xy_mse(run_dir: Path, clip: float = 0.0) -> tuple[float | None, str | None]:
    clip_str = str(float(clip))
    candidates = [
        run_dir / "diag_pipeline" / "rollout" / f"rollout_eval_clip{clip_str}.json",
        run_dir / "plots" / f"rollout_eval_clip{clip_str}.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                rollout = json.load(f)
        except Exception:
            continue
        v = None
        for key in (
            "rollout_final_xy_mse_mean",
            "xy_mse_rollout",
            "rollout_xy_mse",
            "xy_mse",
        ):
            v = _as_float(rollout.get(key))
            if v is not None:
                break
        if v is not None:
            return v, str(path)
    return None, None


def extract_xy_mse(
    summary: dict,
    model_key: str | None = None,
    run_dir: Path | None = None,
) -> tuple[float | None, str | None]:
    """Primary metric: generated airfoil XY-MSE vs target.

    Gradient Diffusion: uses the unclipped full rollout end-to-end trajectory result.
    Model A: uses xy_mse (single direct generation).
    """
    if model_key == "gradient_diffusion_model":
        if run_dir is not None:
            v, source = _read_rollout_clip_xy_mse(run_dir, clip=0.0)
            if v is not None:
                return v, f"rollout_eval_clip0.0:{source}"
        candidates = [
            ("DDM.generation_metrics.rollout_clip_0_0_xy_mse", ("DDM", "generation_metrics", "rollout_clip_0_0_xy_mse")),
            ("DDM.generation_metrics.rollout_clip_0_xy_mse", ("DDM", "generation_metrics", "rollout_clip_0_xy_mse")),
            ("DDM.generation_metrics.xy_mse_rollout", ("DDM", "generation_metrics", "xy_mse_rollout")),
            ("DDM.generation_metrics.rollout_xy_mse", ("DDM", "generation_metrics", "rollout_xy_mse")),
            ("DDM.generation_metrics.xy_mse", ("DDM", "generation_metrics", "xy_mse")),
        ]
    else:
        candidates = [
            ("DDM.generation_metrics.xy_mse", ("DDM", "generation_metrics", "xy_mse")),
            ("one_step.test_local_step.xy_mse", ("one_step", "test_local_step", "xy_mse")),
            ("one_step.direct_jump.xy_mse", ("one_step", "direct_jump", "xy_mse")),
        ]
    for label, path in candidates:
        v = _as_float(_get_nested(summary, path))
        if v is not None:
            return v, label
    return None, None


def extract_aoa_mae(summary: dict) -> tuple[float | None, str | None]:
    """AoA MAE — constraint satisfaction proxy (analog of Volume Fraction Error, Gabe Fig. 6)."""
    candidates = [
        ("DDM.generation_metrics.aoa_mae", ("DDM", "generation_metrics", "aoa_mae")),
        ("DDM.aoa.aoa_mae",                ("DDM", "aoa", "aoa_mae")),
    ]
    for label, path in candidates:
        v = _as_float(_get_nested(summary, path))
        if v is not None:
            return v, label
    return None, None


def extract_contour_rate(summary: dict) -> tuple[float | None, str | None]:
    """Contour extraction success rate (0–1).

    After generation, the evaluation first renormalizes the generated airfoil
    and then tries to compute upper/lower-surface geometry statistics.  A rate
    < 1 means some generated designs were finite enough to sample but not
    usable for those geometry statistics.
    """
    candidates = [
        (
            "DDM.generation_metrics.contour_extraction_success_rate",
            ("DDM", "generation_metrics", "contour_extraction_success_rate"),
        ),
    ]
    for label, path in candidates:
        v = _as_float(_get_nested(summary, path))
        if v is not None:
            return v, label
    return None, None


# ── Data collection ─────────────────────────────────────────────────────────────

def _regime_sort_key(path: Path) -> tuple[int, int]:
    stem = path.stem.replace("metric_summary_", "")
    if stem == "full":
        return (1, 10 ** 9)
    return (0, int(stem))


def _read_training_time(output_dir: Path, regime: str, seed: int, model_key: str) -> float | None:
    """Read training_time.json saved by pipeline.py for a specific run.

    Supports both the old nested layout
    outputs/runs/train<regime>_seed<seed>/<model>/training_time.json and the
    current flat layout outputs/<run_dir>/training_time.json.
    """
    candidates = [
        output_dir / "runs" / f"train{regime}_seed{seed}" / model_key / "training_time.json",
        output_dir / f"{model_key}_n{regime}_s{seed}" / "training_time.json",
        output_dir / f"{model_key}_n{regime}" / "training_time.json",
    ]
    if model_key == "gradient_diffusion_model":
        for variant in GRADIENT_DDM_VARIANTS:
            candidates.extend(
                [
                    output_dir / f"gradient_ddpm_cp128_{variant}_n{regime}_s{seed}" / "training_time.json",
                    output_dir / f"gradient_ddpm_cp128_{variant}_n{regime}" / "training_time.json",
                ]
            )
    if model_key == "model_a":
        candidates.extend(
            [
                output_dir / f"model_a_n{regime}_s{seed}" / "training_time.json",
                output_dir / f"model_a_n{regime}" / "training_time.json",
            ]
        )
    for timing_path in candidates:
        if not timing_path.exists():
            continue
        try:
            with timing_path.open("r", encoding="utf-8") as f:
                d = json.load(f)
            return _as_float(d.get("training_time_seconds"))
        except Exception:
            return None
    return None


def _parse_flat_run_dir(run_dir: Path) -> dict[str, Any] | None:
    """Parse current run folders:

    - model_a_n50_s43
    - gradient_ddpm_cp128_x0_progress_n50_s43
    - gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n50_s43
    - gradient_ddpm_cp128_x0_progress_logmag_n50_s43
    - ..._n748 (seed omitted -> canonical seed 42)
    """
    name = run_dir.name
    patterns = [
        (r"^model_a_n(?P<n>\d+)(?:_s(?P<seed>\d+))?$", "model_a"),
        (
            r"^gradient_ddpm_cp128_(?P<variant>x0_progress(?:[A-Za-z0-9_]+)?)_n(?P<n>\d+)(?:_s(?P<seed>\d+))?$",
            "gradient_diffusion_model",
        ),
    ]
    for pattern, model_key in patterns:
        m = re.match(pattern, name)
        if not m:
            continue
        n_train = int(m.group("n"))
        seed = int(m.group("seed") or 42)
        regime = "full" if n_train == 748 else str(n_train)
        summary_candidates = [
            run_dir / "metrics" / "metrics_summary.json",
            run_dir / "metrics_summary.json",
            run_dir / "metrics" / "metrics_summary_readable.json",
            run_dir / "metrics_summary_readable.json",
        ]
        summary_path = next((p for p in summary_candidates if p.exists()), None)
        if summary_path is None:
            return None
        return {
            "regime": regime,
            "n_train_case_nums": n_train,
            "seed": seed,
            "model": model_key,
            "variant": m.groupdict().get("variant") or "",
            "summary_path": summary_path,
            "run_dir": run_dir,
        }
    return None


def _collect_flat_seed_rows(output_dir: Path, allow_gradient_fallback: bool = False, verbose: bool = False) -> list[dict[str, Any]]:
    parsed_runs: list[dict[str, Any]] = []
    search_dirs = [output_dir]
    if output_dir == DEFAULT_OUTPUT_DIR:
        search_dirs.extend(p for p in GRADIENT_OUTPUT_DIRS if p.exists())
    seen_dirs: set[Path] = set()
    skipped_gradient_variants: list[str] = []
    for root in search_dirs:
        if not root.exists():
            continue
        for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            resolved = run_dir.resolve()
            if resolved in seen_dirs:
                continue
            seen_dirs.add(resolved)
            parsed = _parse_flat_run_dir(run_dir)
            if parsed is None:
                continue
            parsed_runs.append(parsed)
    if verbose:
        print(f"[dataeff] scan roots: {', '.join(str(p) for p in search_dirs)}")
        print(f"[dataeff] parsed flat runs: {len(parsed_runs)}")
        for parsed in sorted(parsed_runs, key=lambda r: (str(r['model']), int(r['n_train_case_nums']), int(r['seed']), str(r.get('variant') or ''))):
            extra = f" variant={parsed.get('variant')}" if parsed["model"] == "gradient_diffusion_model" else ""
            print(f"[dataeff] parsed {parsed['model']} n={parsed['n_train_case_nums']} seed={parsed['seed']}{extra} summary={parsed['summary_path']}")

    best_by_key: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for parsed in parsed_runs:
        key = (
            str(parsed["regime"]),
            int(parsed["n_train_case_nums"]),
            int(parsed["seed"]),
            str(parsed["model"]),
        )
        if parsed["model"] != "gradient_diffusion_model":
            best_by_key[key] = parsed
            continue
        if not allow_gradient_fallback and parsed.get("variant") != PREFERRED_GRADIENT_DDM_VARIANT:
            skipped_gradient_variants.append(str(parsed.get("variant") or ""))
            continue
        current = best_by_key.get(key)
        new_rank = GRADIENT_DDM_VARIANTS.index(parsed["variant"]) if parsed["variant"] in GRADIENT_DDM_VARIANTS else len(GRADIENT_DDM_VARIANTS)
        old_rank = (
            GRADIENT_DDM_VARIANTS.index(current["variant"])
            if current and current.get("variant") in GRADIENT_DDM_VARIANTS
            else len(GRADIENT_DDM_VARIANTS)
        )
        if current is None or new_rank < old_rank:
            best_by_key[key] = parsed
    if verbose and skipped_gradient_variants:
        uniq = sorted(set(skipped_gradient_variants))
        print(
            "[dataeff] skipped gradient variants because --allow-gradient-fallback is off: "
            + ", ".join(uniq)
        )

    rows: list[dict[str, Any]] = []
    for parsed in sorted(best_by_key.values(), key=lambda r: (int(r["n_train_case_nums"]), str(r["model"]), int(r["seed"]))):
        with parsed["summary_path"].open("r", encoding="utf-8") as f:
            model_summary = json.load(f)
        model_key = str(parsed["model"])
        xy_mse, xy_path = extract_xy_mse(
            model_summary,
            model_key=model_key,
            run_dir=Path(parsed["run_dir"]),
        )
        aoa_mae, aoa_path = extract_aoa_mae(model_summary)
        contour_rate, cr_path = extract_contour_rate(model_summary)
        train_time = _read_training_time(
            output_dir,
            str(parsed["n_train_case_nums"]),
            int(parsed["seed"]),
            model_key,
        )
        if model_key == "gradient_diffusion_model":
            gradient_rows = [
                ("gradient_diffusion_model_unclipped", 0.0),
                ("gradient_diffusion_model_clipped", 0.075),
            ]
            for gradient_model_key, clip in gradient_rows:
                clip_xy_mse, clip_xy_path = _read_rollout_clip_xy_mse(Path(parsed["run_dir"]), clip=clip)
                if verbose and clip_xy_mse is None:
                    print(
                        f"[dataeff] WARNING no gradient clip={clip:g} xy_mse for "
                        f"n={parsed['n_train_case_nums']} seed={parsed['seed']} run={parsed['run_dir']}"
                    )
                rows.append(
                    {
                        "regime": parsed["regime"],
                        "n_train_case_nums": int(parsed["n_train_case_nums"]),
                        "seed": int(parsed["seed"]),
                        "model": gradient_model_key,
                        "model_label": MODEL_LABELS.get(gradient_model_key, gradient_model_key),
                        "run_variant": str(parsed.get("variant") or ""),
                        "xy_mse": "" if clip_xy_mse is None else clip_xy_mse,
                        "aoa_mae": "",
                        "contour_rate": "",
                        "training_time_s": "" if train_time is None else train_time,
                        "xy_mse_path": "" if clip_xy_path is None else f"rollout_eval_clip{clip}:{clip_xy_path}",
                        "aoa_mae_path": "",
                        "summary_path": str(parsed["summary_path"]),
                    }
                )
            continue
        if verbose and model_key == "gradient_diffusion_model" and xy_mse is None:
            print(
                f"[dataeff] WARNING no gradient xy_mse for n={parsed['n_train_case_nums']} "
                f"seed={parsed['seed']} run={parsed['run_dir']}"
            )
        rows.append(
            {
                "regime": parsed["regime"],
                "n_train_case_nums": int(parsed["n_train_case_nums"]),
                "seed": int(parsed["seed"]),
                "model": model_key,
                "model_label": MODEL_LABELS.get(model_key, model_key),
                "run_variant": str(parsed.get("variant") or ""),
                "xy_mse": "" if xy_mse is None else xy_mse,
                "aoa_mae": "" if aoa_mae is None else aoa_mae,
                "contour_rate": "" if contour_rate is None else contour_rate,
                "training_time_s": "" if train_time is None else train_time,
                "xy_mse_path": "" if xy_path is None else xy_path,
                "aoa_mae_path": "" if aoa_path is None else aoa_path,
                "summary_path": str(parsed["summary_path"]),
            }
        )
    return rows


def collect_seed_rows(output_dir: Path, allow_gradient_fallback: bool = False, verbose: bool = False) -> list[dict[str, Any]]:
    flat_rows = _collect_flat_seed_rows(output_dir, allow_gradient_fallback=allow_gradient_fallback, verbose=verbose)
    if flat_rows:
        return flat_rows

    rows: list[dict[str, Any]] = []
    for summary_path in sorted(output_dir.glob("metric_summary_*.json"), key=_regime_sort_key):
        if summary_path.name == "metric_summary_index.json":
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            regime_summary = json.load(f)
        regime = str(regime_summary["regime"])
        n_train = int(regime_summary["n_train_case_nums_requested"])
        for seed_key, seed_payload in regime_summary.get("seeds", {}).items():
            seed = int(seed_payload.get("seed", seed_key.replace("seed_", "")))
            for model_key, model_summary in seed_payload.get("models", {}).items():
                xy_mse,      xy_path  = extract_xy_mse(model_summary, model_key=model_key)
                aoa_mae,     aoa_path = extract_aoa_mae(model_summary)
                contour_rate, cr_path = extract_contour_rate(model_summary)
                train_time            = _read_training_time(output_dir, regime, seed, model_key)
                rows.append(
                    {
                        "regime": regime,
                        "n_train_case_nums": n_train,
                        "seed": seed,
                        "model": model_key,
                        "model_label": MODEL_LABELS.get(model_key, model_key),
                        "run_variant": "",
                        "xy_mse":       "" if xy_mse       is None else xy_mse,
                        "aoa_mae":      "" if aoa_mae      is None else aoa_mae,
                        "contour_rate": "" if contour_rate is None else contour_rate,
                        "training_time_s": "" if train_time is None else train_time,
                        "xy_mse_path":  "" if xy_path      is None else xy_path,
                        "aoa_mae_path": "" if aoa_path     is None else aoa_path,
                        "summary_path": str(summary_path),
                    }
                )
    return rows


def aggregate_rows(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import numpy as np

    metrics = ["xy_mse", "aoa_mae", "contour_rate", "training_time_s"]
    grouped: dict[tuple[str, int, str], dict[str, list[float]]] = {}
    labels:  dict[tuple[str, int, str], str] = {}

    for row in seed_rows:
        key = (str(row["regime"]), int(row["n_train_case_nums"]), str(row["model"]))
        if key not in grouped:
            grouped[key] = {m: [] for m in metrics}
        for m in metrics:
            if row[m] != "":
                grouped[key][m].append(float(row[m]))
        labels[key] = str(row["model_label"])

    aggregate: list[dict[str, Any]] = []
    for (regime, n_train, model), metric_lists in sorted(
        grouped.items(), key=lambda item: (item[0][1], item[0][2])
    ):
        entry: dict[str, Any] = {
            "regime": regime,
            "n_train_case_nums": n_train,
            "model": model,
            "model_label": labels[(regime, n_train, model)],
        }
        for m in metrics:
            vals = metric_lists[m]
            arr = np.asarray(vals, dtype=np.float64) if vals else np.array([], dtype=np.float64)
            entry[f"{m}_n_seeds"] = int(len(arr))
            entry[f"{m}_mean"] = float(np.mean(arr))    if len(arr) else float("nan")
            entry[f"{m}_std"]  = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            entry[f"{m}_min"]  = float(np.min(arr))    if len(arr) else float("nan")
            entry[f"{m}_max"]  = float(np.max(arr))    if len(arr) else float("nan")
        aggregate.append(entry)
    return aggregate


# ── CSV output ──────────────────────────────────────────────────────────────────

def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ── Plotting ────────────────────────────────────────────────────────────────────

def _apply_paper_style() -> None:
    """Replicate the visual style of Gabe's paper (Figs. 5 & 6)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#e8e8e8",
            "axes.grid": True,
            "grid.color": "white",
            "grid.linewidth": 1.2,
            "grid.alpha": 1.0,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def _has_any_finite(aggregate: list[dict], metric_key: str) -> bool:
    return any(not math.isnan(r.get(f"{metric_key}_mean", float("nan"))) for r in aggregate)


def plot_metric_curve(
    aggregate: list[dict[str, Any]],
    path: Path,
    metric_key: str,
    ylabel: str,
    title: str,
    log_scale: bool = True,
    invert_better: bool = False,
) -> None:
    """One data-efficiency curve per model, with mean line and shaded seed spread."""
    import numpy as np
    import matplotlib.pyplot as plt

    if not _has_any_finite(aggregate, metric_key):
        print(f"[plot] No finite values for '{metric_key}', skipping {path.name}.")
        return

    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    y_bounds: list[float] = []

    models_present = sorted(
        {str(r["model"]) for r in aggregate if not math.isnan(r.get(f"{metric_key}_mean", float("nan")))}
    )

    for model in models_present:
        model_rows = sorted(
            [r for r in aggregate if r["model"] == model],
            key=lambda r: int(r["n_train_case_nums"]),
        )
        x    = np.asarray([int(r["n_train_case_nums"])       for r in model_rows], dtype=np.float64)
        y    = np.asarray([float(r[f"{metric_key}_mean"])    for r in model_rows], dtype=np.float64)
        yerr = np.asarray([float(r[f"{metric_key}_std"])     for r in model_rows], dtype=np.float64)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr)
        x, y, yerr = x[finite], y[finite], yerr[finite]
        if not len(x):
            continue

        style = MODEL_STYLES.get(model, {})
        color = style.get("color", None)
        marker = style.get("marker", "o")
        ax.plot(
            x, y,
            marker=marker,
            color=color,
            linewidth=2.0,
            markersize=7,
            label=MODEL_LABELS.get(model, model),
        )
        lower = y - yerr
        upper = y + yerr
        if log_scale:
            lower = np.maximum(lower, np.finfo(float).tiny)
        ax.fill_between(x, lower, upper, color=color, alpha=0.18, linewidth=0)
        y_bounds.extend([float(np.min(lower)), float(np.max(upper))])

    xticks = sorted({int(r["n_train_case_nums"]) for r in aggregate})
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks])

    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(plt.LogLocator(base=10.0, subs="auto", numticks=10))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.grid(True, which="minor", color="white", linewidth=0.6, alpha=0.7)
        if y_bounds:
            y_min = min(v for v in y_bounds if v > 0)
            y_max = max(y_bounds)
            pad = (y_max / y_min) ** 0.06
            y_lo = y_min / pad
            y_hi = y_max * pad
            y_mid = (y_lo * y_hi) ** 0.5
            ax.set_ylim(y_lo, y_hi)
            ax.set_yticks([y_lo, y_mid, y_hi])
            ax.set_yticklabels([f"{v:.1e}" for v in [y_lo, y_mid, y_hi]])
    elif metric_key == "contour_rate":
        ax.set_ylim(0.0, 1.02)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["0.0", "0.5", "1.0"])
    elif y_bounds:
        y_min = min(y_bounds)
        y_max = max(y_bounds)
        pad = 0.05 * max(y_max - y_min, abs(y_max), 1.0)
        y_lo = max(0.0, y_min - pad)
        y_hi = y_max + pad
        y_mid = 0.5 * (y_lo + y_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_yticks([y_lo, y_mid, y_hi])
        ax.set_yticklabels([f"{v:.2f}" for v in [y_lo, y_mid, y_hi]])

    ax.set_xlabel("Dataset Size (training optimization runs)", labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.9)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plot_all(aggregate: list[dict[str, Any]], output_dir: Path) -> None:
    """Generate all data-efficiency plots."""
    # ── Fig. 5 analog: XY MSE vs Dataset Size (log scale) ──
    plot_metric_curve(
        aggregate,
        output_dir / "data_efficiency_xy_mse.png",
        metric_key="xy_mse",
        ylabel="Generated Airfoil XY MSE",
        title="Airfoil XY MSE vs. Dataset Size",
        log_scale=True,
    )

    # ── Fig. 6 analog: AoA MAE vs Dataset Size (linear scale) ──
    plot_metric_curve(
        aggregate,
        output_dir / "data_efficiency_aoa_mae.png",
        metric_key="aoa_mae",
        ylabel="Angle-of-Attack MAE (°)",
        title="AoA MAE vs. Dataset Size",
        log_scale=False,
    )

    # ── Contour Extraction Rate (geometric validity, higher = better) ──
    plot_metric_curve(
        aggregate,
        output_dir / "data_efficiency_contour_rate.png",
        metric_key="contour_rate",
        ylabel="Contour Extraction Success Rate",
        title="Geometric Validity vs. Dataset Size",
        log_scale=False,
    )

    # ── Training Time vs Dataset Size ──
    plot_metric_curve(
        aggregate,
        output_dir / "data_efficiency_training_time.png",
        metric_key="training_time_s",
        ylabel="Training Time (seconds)",
        title="Training Time vs. Dataset Size",
        log_scale=True,
    )


# ── CLI entry point ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot data-efficiency curves from per-run metrics_summary.json files."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--allow-gradient-fallback",
        action="store_true",
        help="Fill missing Gradient Diffusion regimes with older gradient variants. Default: strict preferred variant only.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every parsed flat run and skipped Gradient Diffusion variant.",
    )
    args = parser.parse_args()

    seed_rows = collect_seed_rows(
        args.output_dir,
        allow_gradient_fallback=args.allow_gradient_fallback,
        verbose=args.verbose,
    )
    if not seed_rows:
        raise RuntimeError(
            f"No run metrics found in {args.output_dir}. Expected folders like "
            "model_a_n50_s43/metrics/metrics_summary.json or "
            "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n50_s43/metrics/metrics_summary.json "
            "(preferred) or gradient_ddpm_cp128_x0_progress_n50_s43/metrics/metrics_summary.json "
            "(fallback). "
            "Run pipeline.py first."
        )
    print(f"[collect] read {len(seed_rows)} seed/model/regime rows from {args.output_dir}")

    aggregate = aggregate_rows(seed_rows)

    seed_fieldnames = [
        "regime", "n_train_case_nums", "seed", "model", "model_label", "run_variant",
        "xy_mse", "aoa_mae", "contour_rate", "training_time_s",
        "xy_mse_path", "aoa_mae_path", "summary_path",
    ]
    agg_fieldnames = [
        "regime", "n_train_case_nums", "model", "model_label",
        "xy_mse_n_seeds",       "xy_mse_mean",       "xy_mse_std",       "xy_mse_min",       "xy_mse_max",
        "aoa_mae_n_seeds",      "aoa_mae_mean",      "aoa_mae_std",      "aoa_mae_min",      "aoa_mae_max",
        "contour_rate_n_seeds", "contour_rate_mean", "contour_rate_std", "contour_rate_min", "contour_rate_max",
        "training_time_s_n_seeds", "training_time_s_mean", "training_time_s_std",
        "training_time_s_min", "training_time_s_max",
    ]

    write_csv(seed_rows, args.output_dir / "data_efficiency_seed_metrics.csv", seed_fieldnames)
    write_csv(aggregate, args.output_dir / "data_efficiency_aggregate.csv",    agg_fieldnames)
    print(f"wrote {args.output_dir / 'data_efficiency_seed_metrics.csv'}")
    print(f"wrote {args.output_dir / 'data_efficiency_aggregate.csv'}")

    plot_all(aggregate, args.output_dir)


if __name__ == "__main__":
    main()
