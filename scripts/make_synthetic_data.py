"""Write a tiny synthetic dataset in the format the training code expects.

It only checks that the code runs end to end. The shapes are perturbed NACA-style
airfoils, not optimized designs, so metrics computed on them are meaningless.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

N_POINTS = 192


def airfoil(thickness: float, camber: float) -> np.ndarray:
    """Closed contour (2, N): trailing edge -> upper -> leading edge -> lower -> trailing edge."""
    theta = np.linspace(0.0, 2.0 * np.pi, N_POINTS)
    x = 0.5 * (1.0 + np.cos(theta))
    half = 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    y = np.where(theta <= np.pi, half, -half) + 4 * camber * x * (1 - x)
    return np.stack([x, y])


def make_split(rng, first_case: int, n_cases: int):
    rows, shapes = [], []
    for case_num in range(first_case, first_case + n_cases):
        n_slices = int(rng.integers(12, 20))
        t0, t1 = rng.uniform(0.12, 0.16), rng.uniform(0.08, 0.11)
        c0, c1 = rng.uniform(0.0, 0.02), rng.uniform(0.01, 0.04)
        flow = dict(mach=rng.uniform(0.4, 0.8), reynolds=rng.uniform(1e6, 1e7),
                    cl_target=rng.uniform(0.5, 1.2), area_target=rng.uniform(0.7, 0.95))
        for s in range(n_slices):
            w = 1 - np.exp(-4 * s / (n_slices - 1))
            shapes.append(airfoil(t0 + w * (t1 - t0) + rng.normal(0, 5e-4), c0 + w * (c1 - c0)))
            rows.append(dict(case_num=case_num, slice_num=s, initial=int(s == 0),
                             final=int(s == n_slices - 1), alpha=1.0 + w * flow["cl_target"], **flow))
    return pd.DataFrame(rows), np.asarray(shapes, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = p.parse_args()
    rng = np.random.default_rng(0)
    splits = [make_split(rng, start, n) for start, n in ((0, 24), (100, 6), (200, 6))]  # train, test, val
    args.out.mkdir(parents=True, exist_ok=True)
    for name, idx in (("train_test_val.pkl", 0), ("train_test_val_airfoils.pkl", 1)):
        with (args.out / name).open("wb") as f:
            pickle.dump(tuple(s[idx] for s in splits), f)
    print(f"wrote synthetic dataset to {args.out}")


if __name__ == "__main__":
    main()
