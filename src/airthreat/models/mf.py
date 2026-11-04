"""Гаусові функції належності: параметризація σ і ініціалізація (сітка термів, fuzzy c-means)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SIGMA_FLOOR = 1e-3  # σ = softplus(raw) + 1e-3 > 0
MIN_SIGMA = 0.05  # мінімальна початкова ширина терма у шкалі [0, 1]
MIN_GAP = 0.05  # якщо квантилі ближчі, центри ставимо рівномірно


def sigma_from_raw(raw: torch.Tensor) -> torch.Tensor:
    return F.softplus(raw) + SIGMA_FLOOR


def inv_softplus(sigma) -> torch.Tensor:
    """raw, для якого sigma_from_raw(raw) = sigma (sigma > 1e-3)."""
    s = torch.as_tensor(np.asarray(sigma, dtype=np.float32)) - SIGMA_FLOOR
    return torch.log(torch.expm1(s))


def grid_centers(u, n: int) -> np.ndarray:
    """n центрів термів за квантилями 10…90 % даних; рівномірно 0.1…0.9, якщо квантилі злипаються."""
    u = np.asarray(u, dtype=float)
    if n == 1:
        return np.array([0.5])
    if u.size == 0:
        return np.linspace(0.1, 0.9, n)
    q = np.quantile(u, np.linspace(0.1, 0.9, n))
    if np.diff(q).min() < MIN_GAP:
        return np.linspace(0.1, 0.9, n)
    return q


def init_sigmas(centers) -> np.ndarray:
    """σ терма = половина відстані до найближчого сусіда (не менше 0.05); 0.25 для одного терма."""
    c = np.asarray(centers, dtype=float)
    if c.size == 1:
        return np.array([0.25])
    gaps = np.diff(c)
    left = np.r_[gaps[0], gaps]
    right = np.r_[gaps, gaps[-1]]
    return np.maximum(0.5 * np.minimum(left, right), MIN_SIGMA)


def fcm_init(X: np.ndarray, n_rules: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Центри (R, d) і σ (R, d) правил з нечіткої кластеризації c-means (scikit-fuzzy).

    σ — зважене членством СКВ точок навколо центру, обрізане до [0.05, 0.5].
    """
    import skfuzzy

    X = np.asarray(X, dtype=float)
    if len(X) < n_rules:
        raise ValueError(f"для FCM потрібно щонайменше {n_rules} рядків, а є {len(X)}")
    cntr, u, *_ = skfuzzy.cluster.cmeans(X.T, c=n_rules, m=2.0, error=1e-5, maxiter=300, seed=seed)
    um = u**2
    d2 = (X[None, :, :] - cntr[:, None, :]) ** 2
    sigma = np.sqrt((um[:, :, None] * d2).sum(axis=1) / um.sum(axis=1)[:, None])
    return cntr, np.clip(sigma, 0.05, 0.5)
