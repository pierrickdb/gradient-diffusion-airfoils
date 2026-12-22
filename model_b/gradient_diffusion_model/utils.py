import random
import numpy as np
import torch

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def pick_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)

def standardize_np(x, mean=None, std=None, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    if mean is None:
        mean = x.mean(axis=0, keepdims=True).astype(np.float32)
    if std is None:
        std = x.std(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(std, eps).astype(np.float32)
    return ((x - mean) / std).astype(np.float32), mean, std
