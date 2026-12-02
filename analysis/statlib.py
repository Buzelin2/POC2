"""Resampling tests used throughout the appendix.

Mirrors the procedures declared in the Statistical Analysis section: bootstrap
CIs over items, permutation tests for independent personal-impersonal
contrasts, and sign-flip tests for paired within-item contrasts.
"""
import numpy as np

B = 10000
SEED = 20260824


def _rng(seed=SEED):
    return np.random.default_rng(seed)


def boot_ci(x, stat=np.mean, alpha=0.05, b=B, seed=SEED):
    x = np.asarray(x, float)
    rng = _rng(seed)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    vals = stat(x[idx], axis=1)
    return float(stat(x)), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def boot_ci_diff(x, y, alpha=0.05, b=B, seed=SEED):
    """Bootstrap CI for mean(x) - mean(y), resampling each group independently."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = _rng(seed)
    dx = x[rng.integers(0, len(x), size=(b, len(x)))].mean(1)
    dy = y[rng.integers(0, len(y), size=(b, len(y)))].mean(1)
    d = dx - dy
    return float(x.mean() - y.mean()), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def perm_p(x, y, b=B, seed=SEED):
    """Two-sided permutation test on the difference in means."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = x.mean() - y.mean()
    pool = np.concatenate([x, y])
    n = len(x)
    rng = _rng(seed)
    cnt = 0
    for _ in range(b):
        rng.shuffle(pool)
        if abs(pool[:n].mean() - pool[n:].mean()) >= abs(obs) - 1e-12:
            cnt += 1
    return float((cnt + 1) / (b + 1))


def signflip_p(d, b=B, seed=SEED):
    """Two-sided sign-flip test for paired differences."""
    d = np.asarray(d, float)
    obs = d.mean()
    rng = _rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(b, len(d)))
    null = (signs * d).mean(1)
    return float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (b + 1))


def boot_ci_paired(d, alpha=0.05, b=B, seed=SEED):
    return boot_ci(d, alpha=alpha, b=b, seed=seed)


def fmt_p(p):
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0").replace("0.", ".")
