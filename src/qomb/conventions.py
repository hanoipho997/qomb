"""Canonical phase-space conventions for :mod:`qomb`.

The public representation is deliberately kept independent from the
interleaved ``qpqp``/``xpxp`` layout used by several external CV packages.
All public vectors, displacement rows, and symplectic matrices use

``x = (q_0, ..., q_{N-1}, p_0, ..., p_{N-1})`` (``qqpp`` ordering)

with ``[q_j, p_k] = i delta_jk``.  Thus ``hbar = 1`` and the vacuum
quadrature variance is ``1/2``.  Convert at an external-library boundary
only; do not mix a backend's ordering with the public contract.
"""

from __future__ import annotations

import math

import numpy as np

HBAR = 1.0
"""Public hbar value; hence ``[q, p] = i``."""

ORDERING = "qqpp"
"""Canonical public quadrature ordering."""

EXTERNAL_QPQP_ORDERING = "qpqp"
"""Interleaved ordering used by external CV-library adapters."""

LCG_PLUS_HBAR = 2.0
"""Internal Gaussian-data normalization used by the wrapped ``lcg_plus`` API."""

VACUUM_VARIANCE = HBAR / 2.0
SQRT_PI = float(math.sqrt(math.pi * HBAR))
STABILIZER_SHIFT = 2.0 * SQRT_PI
SQRT_2PI = float(math.sqrt(2.0 * math.pi * HBAR))


def _num_modes(width: int) -> int:
    width = int(width)
    if width < 0 or width % 2:
        raise ValueError(f"phase-space width must be a non-negative even integer, got {width}.")
    return width // 2


def qqpp_permutation(num_modes: int) -> np.ndarray:
    """Return indices mapping a qqpp vector into interleaved qpqp order.

    ``x_qpqp = x_qqpp[qqpp_permutation(n)]``.
    """

    n = int(num_modes)
    if n < 0:
        raise ValueError("num_modes must be non-negative.")
    return np.array([index for mode in range(n) for index in (mode, n + mode)], dtype=int)


def _permute_phase_space(values: np.ndarray, *, to_qpqp: bool) -> np.ndarray:
    """Permute a phase-space vector, bank of vectors, or square matrix."""

    array = np.asarray(values)
    if array.ndim == 0:
        raise ValueError("cannot permute a scalar phase-space value.")
    n = _num_modes(array.shape[-1])
    forward = qqpp_permutation(n)
    indices = forward if to_qpqp else np.argsort(forward)
    # A square trailing pair represents a covariance/symplectic matrix.  A
    # non-square array is treated as a bank of vectors along its last axis.
    if array.ndim >= 2 and array.shape[-2] == array.shape[-1]:
        return np.take(np.take(array, indices, axis=-2), indices, axis=-1)
    return np.take(array, indices, axis=-1)


def qqpp_to_qpqp(values: np.ndarray) -> np.ndarray:
    """Convert public qqpp vectors or matrices to an external qpqp layout."""

    return _permute_phase_space(values, to_qpqp=True)


def qpqp_to_qqpp(values: np.ndarray) -> np.ndarray:
    """Convert external qpqp vectors or matrices to the public qqpp layout."""

    return _permute_phase_space(values, to_qpqp=False)


# ``xpxp`` is an older spelling for the same interleaved layout.  These names
# are adapters, not alternate public conventions.
xpxp_to_qqpp = qpqp_to_qqpp
qqpp_to_xpxp = qqpp_to_qpqp


def q_indices(num_modes: int) -> np.ndarray:
    """Indices of all q coordinates in a canonical qqpp vector."""

    n = int(num_modes)
    if n < 0:
        raise ValueError("num_modes must be non-negative.")
    return np.arange(n, dtype=int)


def p_indices(num_modes: int) -> np.ndarray:
    """Indices of all p coordinates in a canonical qqpp vector."""

    n = int(num_modes)
    if n < 0:
        raise ValueError("num_modes must be non-negative.")
    return n + np.arange(n, dtype=int)


def q_index(mode: int, num_modes: int) -> int:
    """Index of ``q_mode`` in a qqpp vector."""

    mode = int(mode)
    n = int(num_modes)
    if not 0 <= mode < n:
        raise ValueError(f"mode {mode} outside 0..{n - 1}.")
    return mode


def p_index(mode: int, num_modes: int) -> int:
    """Index of ``p_mode`` in a qqpp vector."""

    mode = int(mode)
    n = int(num_modes)
    if not 0 <= mode < n:
        raise ValueError(f"mode {mode} outside 0..{n - 1}.")
    return n + mode


def symplectic_form(num_modes: int) -> np.ndarray:
    """Return ``J = [[0, I], [-I, 0]]`` in canonical qqpp ordering."""

    n = int(num_modes)
    if n < 0:
        raise ValueError("num_modes must be non-negative.")
    out = np.zeros((2 * n, 2 * n), dtype=float)
    out[:n, n:] = np.eye(n)
    out[n:, :n] = -np.eye(n)
    return out


def symplectic_error(matrix: np.ndarray) -> float:
    """Return the max-norm error in ``S.T @ J @ S == J`` for qqpp data."""

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected a square symplectic matrix, got {matrix.shape}.")
    j = symplectic_form(_num_modes(matrix.shape[0]))
    return float(np.max(np.abs(matrix.T @ j @ matrix - j))) if matrix.size else 0.0


def rescale_coordinate(values: np.ndarray | float, *, hbar_from: float, hbar_to: float = HBAR):
    """Rescale a physical quadrature length between hbar conventions."""

    hbar_from = float(hbar_from)
    hbar_to = float(hbar_to)
    if hbar_from <= 0.0 or hbar_to <= 0.0:
        raise ValueError("hbar values must be positive.")
    return np.asarray(values) * math.sqrt(hbar_to / hbar_from)


def rescale_covariance(values: np.ndarray, *, hbar_from: float, hbar_to: float = HBAR) -> np.ndarray:
    """Rescale a covariance matrix between hbar conventions."""

    hbar_from = float(hbar_from)
    hbar_to = float(hbar_to)
    if hbar_from <= 0.0 or hbar_to <= 0.0:
        raise ValueError("hbar values must be positive.")
    return np.asarray(values) * (hbar_to / hbar_from)


def rescale_generator(values: np.ndarray | float, *, hbar_from: float, hbar_to: float = HBAR):
    """Rescale coefficients in an invariant phase ``beta.T @ x``."""

    hbar_from = float(hbar_from)
    hbar_to = float(hbar_to)
    if hbar_from <= 0.0 or hbar_to <= 0.0:
        raise ValueError("hbar values must be positive.")
    return np.asarray(values) * math.sqrt(hbar_from / hbar_to)


def rescale_state_data_to_hbar(
    means: np.ndarray,
    covariances: np.ndarray,
    hbar_from: float,
    hbar_to: float = HBAR,
) -> tuple[np.ndarray, np.ndarray]:
    """Rescale Gaussian means and covariances without changing their ordering."""

    return (
        np.asarray(rescale_coordinate(means, hbar_from=hbar_from, hbar_to=hbar_to)),
        np.asarray(rescale_covariance(covariances, hbar_from=hbar_from, hbar_to=hbar_to)),
    )


def Delta_to_dB(delta: np.ndarray | float) -> np.ndarray:
    """Convert vacuum-normalized effective squeezing to dB."""

    return -10.0 * np.log10(np.asarray(delta, dtype=float) ** 2)


def dB_to_Delta(delta_db: np.ndarray | float) -> np.ndarray:
    """Inverse of :func:`Delta_to_dB`."""

    return 10.0 ** (-np.asarray(delta_db, dtype=float) / 20.0)


__all__ = [
    "HBAR",
    "ORDERING",
    "EXTERNAL_QPQP_ORDERING",
    "LCG_PLUS_HBAR",
    "VACUUM_VARIANCE",
    "SQRT_PI",
    "STABILIZER_SHIFT",
    "SQRT_2PI",
    "qqpp_permutation",
    "qqpp_to_qpqp",
    "qpqp_to_qqpp",
    "qqpp_to_xpxp",
    "xpxp_to_qqpp",
    "q_indices",
    "p_indices",
    "q_index",
    "p_index",
    "symplectic_form",
    "symplectic_error",
    "rescale_coordinate",
    "rescale_covariance",
    "rescale_generator",
    "rescale_state_data_to_hbar",
    "Delta_to_dB",
    "dB_to_Delta",
]
