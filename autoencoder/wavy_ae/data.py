from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_raw_splits(data_dir: str | Path):
    data_dir = Path(data_dir)
    _, _, _ = (None, None, None)
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    af_train, af_test, af_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    return (
        np.asarray(af_train, dtype=np.float32),
        np.asarray(af_val, dtype=np.float32),
        np.asarray(af_test, dtype=np.float32),
    )


def renorm_batch(airfoils: np.ndarray) -> np.ndarray:
    """Chord-normalize a batch of (N, 2, M) contours: x->[0,1], y/chord, TE centered."""
    af = np.asarray(airfoils, dtype=np.float32).copy()
    x = af[:, 0, :]
    y = af[:, 1, :]
    x = x - x.min(axis=1, keepdims=True)
    chord = np.maximum(x.max(axis=1, keepdims=True), 1e-8)
    x = x / chord
    y = y / chord
    te = 0.5 * (y[:, 0:1] + y[:, -1:])
    y = y - te
    af[:, 0, :] = x
    af[:, 1, :] = y
    return af


def waviness_scores(airfoils: np.ndarray, lo=0.2, hi=0.8) -> np.ndarray:
    """Per-contour mid-chord waviness: std of the local 2nd difference (curvature
    proxy) of the contour points whose renormalized x lies in [lo, hi]."""
    af = np.asarray(airfoils, dtype=np.float32)
    x = af[:, 0, :]
    xmin = x.min(axis=1, keepdims=True)
    chord = np.maximum(x.max(axis=1, keepdims=True) - xmin, 1e-8)
    xn = (x - xmin) / chord                                   # (N, M)
    d2 = af[:, :, 2:] - 2.0 * af[:, :, 1:-1] + af[:, :, :-2]  # (N, 2, M-2)
    curv = np.linalg.norm(d2, axis=1)                         # (N, M-2)
    xmid = xn[:, 1:-1]
    mask = (xmid >= lo) & (xmid <= hi)
    out = np.zeros(len(af), dtype=np.float32)
    for i in range(len(af)):
        c = curv[i][mask[i]]
        out[i] = float(np.std(c)) if c.size else 0.0
    return out


def sample_weights(waviness: np.ndarray, power=1.5, wmin=1.0, wmax=6.0) -> np.ndarray:
    w = np.asarray(waviness, dtype=np.float32)
    med = float(np.median(w[w > 0])) if np.any(w > 0) else 1.0
    med = max(med, 1e-8)
    out = np.clip((w / med) ** float(power), float(wmin), float(wmax)).astype(np.float32)
    return out


class WavyAirfoilDataset(Dataset):
    def __init__(self, airfoils_renorm: np.ndarray, weights: np.ndarray | None = None):
        self.x = np.asarray(airfoils_renorm, dtype=np.float32)
        self.w = (np.ones(len(self.x), dtype=np.float32) if weights is None
                  else np.asarray(weights, dtype=np.float32))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.from_numpy(self.x[idx]), torch.tensor(self.w[idx], dtype=torch.float32)
