"""Метод аналізу ієрархій (МАІ, Сааті): ваги з матриці попарних порівнянь і узгодженість."""

from __future__ import annotations

import numpy as np

RANDOM_INDEX: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_weights(matrix: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ваги (головний власний вектор, сума 1), λ_max і відношення узгодженості CR."""
    a = np.asarray(matrix, dtype=float)
    n = a.shape[0]
    values, vectors = np.linalg.eig(a)
    k = int(np.argmax(values.real))
    lam = float(values[k].real)
    w = np.abs(vectors[:, k].real)
    w = w / w.sum()
    cr = 0.0 if n <= 2 else ((lam - n) / (n - 1)) / RANDOM_INDEX[n]
    return w, lam, float(cr)
