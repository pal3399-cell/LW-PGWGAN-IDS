"""LW-PGWGAN-IDS v2 building blocks: overlap-safe filtering, validated per-class augmentation,
and per-class decision calibration."""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors


def safe_filter(S, c, X, y, k=5, min_same=3, nn=None):
    """Keep synthetic records of class c whose k nearest real training records are mostly class c."""
    if len(S) == 0: return S
    nn = nn or NearestNeighbors(n_neighbors=k).fit(X)
    _, idx = nn.kneighbors(S, k)
    return S[(y[idx] == c).sum(1) >= min_same]


def calibrate(P, y, K, grid=np.arange(-3, 3.01, 0.25), rounds=3):
    """Per-class additive biases on log-probabilities maximizing macro-F1 on (P, y)."""
    L = np.log(np.clip(P, 1e-9, 1)); b = np.zeros(K)
    def f(bb): return f1_score(y, (L + bb).argmax(1), average="macro", labels=list(range(K)), zero_division=0)
    best = f(b)
    for _ in range(rounds):
        changed = False
        for c in range(K):
            for g in grid:
                bb = b.copy(); bb[c] = g; v = f(bb)
                if v > best + 1e-9: best, b, changed = v, bb, True
        if not changed: break
    return b


def apply_bias(P, b): return (np.log(np.clip(P, 1e-9, 1)) + b).argmax(1)


def split_val(yv, seed=0):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(yv))
    try: a, b = train_test_split(idx, test_size=0.5, stratify=yv, random_state=seed)
    except ValueError: a, b = train_test_split(idx, test_size=0.5, random_state=seed)
    return a, b
