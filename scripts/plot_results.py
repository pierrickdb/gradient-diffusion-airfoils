"""Redraw the main data-efficiency figure from results/data_efficiency.csv."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    df = pd.read_csv(ROOT / "results" / "data_efficiency.csv")
    series = [
        ("model_a_xy_mse", "Model A: predicts the final design", "#2a78d6"),
        ("model_b_xy_mse_clipped", "Model B: rolls out optimizer steps", "#eb6834"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col, label, color in series:
        y = df[col] * 1e5
        ax.plot(df["n_runs"], y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=label)
        ax.annotate(f"{y.iloc[-1]:.2f}", (df["n_runs"].iloc[-1], y.iloc[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set(xlim=(20, 800), ylim=(0, 7), xticks=[50, 100, 200, 300, 500, 700],
           xlabel="Training set size (optimization runs)", ylabel="Airfoil error, xy MSE (×10⁻⁵)")
    ax.set_title("More data helps Model A far more than Model B", loc="left", color=INK, fontsize=13)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    out = ROOT / "figures" / "data_efficiency.png"
    fig.savefig(out, dpi=180, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
