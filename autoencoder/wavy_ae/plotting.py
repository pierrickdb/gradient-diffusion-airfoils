from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401
    plt.style.use("science")
except Exception:
    pass

C_TARGET = "black"
C_BASE = "#ff7f0e"   # orange: baseline (current) AE
C_NEW = "#9467bd"    # purple: new wavy-trained AE


def plot_loss_curve(history, out_png):
    out_png = Path(out_png)
    if not history.get("epoch"):
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["test_recon_mse"], label="test recon mse")
    ax.plot(history["epoch"], history["test_wavy_shape_mse"], label="test wavy_third shape_mse")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_yscale("log")
    ax.legend(); ax.grid(alpha=0.25); plt.tight_layout()
    plt.savefig(out_png, dpi=200); plt.close(fig)


def plot_waviest_reconstructions(airfoils_renorm, waviness, recon_base, recon_new, out_png, n=8):
    """Top-n waviest test contours: full overlay + mid-chord zoom, target vs
    baseline-AE recon vs new-AE recon."""
    out_png = Path(out_png)
    order = np.argsort(-np.asarray(waviness))[:n]
    rows = len(order)
    fig, ax = plt.subplots(rows, 2, figsize=(11, 2.4 * rows))
    if rows == 1:
        ax = np.asarray([ax])
    for r, idx in enumerate(order):
        t = airfoils_renorm[idx]
        for col, zoom in enumerate((False, True)):
            a = ax[r, col]
            a.plot(t[0], t[1], color=C_TARGET, lw=1.4, label="target")
            if recon_base is not None:
                a.plot(recon_base[idx][0], recon_base[idx][1], color=C_BASE, lw=1.1, label="current AE")
            a.plot(recon_new[idx][0], recon_new[idx][1], color=C_NEW, lw=1.1, label="new AE")
            if zoom:
                a.set_xlim(0.2, 0.8)
                xm = t[0]
                mid = (xm >= 0.2) & (xm <= 0.8)
                if np.any(mid):
                    ym = t[1][mid]
                    pad = 0.02
                    a.set_ylim(float(ym.min()) - pad, float(ym.max()) + pad)
                a.set_title(f"idx {idx} — mid-chord zoom"); a.grid(alpha=0.25)
                a.set_xticks([]); a.set_yticks([])
            else:
                a.set_aspect("equal"); a.axis("off")
                a.set_title(f"idx {idx} — full")
            if r == 0 and col == 0:
                a.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200); plt.close(fig)
    print(f"[plot] {out_png}")
