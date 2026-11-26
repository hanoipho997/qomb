"""Gaussian gate matrices in the canonical hbar=1, qqpp convention.

Public phase-space vectors use ``(q_0, ..., q_{N-1}, p_0, ..., p_{N-1})``.
The explicitly suffixed ``*_xpxp`` helpers remain only as compatibility
adapters for historical external data; new code must use the unsuffixed or
``*_qqpp`` names below.
"""

from __future__ import annotations

import numpy as np

from .conventions import HBAR, qqpp_to_qpqp, symplectic_form
from .conventions import symplectic_error as _symplectic_error


def j_matrix(num_modes: int) -> np.ndarray:
    """Return ``J = [[0,I],[-I,0]]`` in canonical qqpp ordering."""

    return symplectic_form(int(num_modes))


def symplectic_error_qqpp(matrix: np.ndarray) -> float:
    """Maximum absolute error in the qqpp symplectic identity ``S.T J S = J``."""

    return _symplectic_error(matrix)


def validate_symplectic_qqpp(matrix: np.ndarray, *, atol: float = 1e-10) -> np.ndarray:
    """Return a qqpp matrix after validating its symplectic identity."""

    matrix = np.asarray(matrix, dtype=float)
    error = symplectic_error_qqpp(matrix)
    if error > float(atol):
        raise ValueError(f"matrix is not symplectic in qqpp ordering: error={error:.3e}")
    return matrix


def rotation(num_modes: int, mode: int, angle: float) -> np.ndarray:
    """Single-mode phase-space rotation in canonical qqpp coordinates.

    It implements ``q' = cos(angle) q + sin(angle) p`` for ``mode``.
    """

    n = int(num_modes)
    m = int(mode)
    if not 0 <= m < n:
        raise ValueError(f"mode {mode} outside 0..{n - 1}.")
    out = np.eye(2 * n)
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    rows = [m, n + m]
    out[np.ix_(rows, rows)] = np.array([[cosine, sine], [-sine, cosine]], dtype=float)
    return out


def squeezer(num_modes: int, mode: int, r: float) -> np.ndarray:
    """Single-mode q-squeezer: ``q -> exp(-r)q``, ``p -> exp(r)p``."""

    n = int(num_modes)
    m = int(mode)
    if not 0 <= m < n:
        raise ValueError(f"mode {mode} outside 0..{n - 1}.")
    out = np.eye(2 * n)
    out[m, m] = float(np.exp(-float(r)))
    out[n + m, n + m] = float(np.exp(float(r)))
    return out


def shear(num_modes: int, mode: int, shear: float) -> np.ndarray:
    """Single-mode quadratic-phase shear ``p -> p + shear*q``."""

    n = int(num_modes)
    m = int(mode)
    if not 0 <= m < n:
        raise ValueError(f"mode {mode} outside 0..{n - 1}.")
    out = np.eye(2 * n)
    out[n + m, m] = float(shear)
    return out


def sum_gate(num_modes: int, control: int, target: int, gain: float = 1.0) -> np.ndarray:
    """CV SUM/CX ``exp(-i gain q_control p_target)`` in qqpp ordering."""

    n = int(num_modes)
    control = int(control)
    target = int(target)
    if control == target:
        raise ValueError("control and target must be different modes.")
    if not (0 <= control < n and 0 <= target < n):
        raise ValueError(f"control/target outside 0..{n - 1}.")
    out = np.eye(2 * n)
    out[target, control] += float(gain)
    out[n + control, n + target] -= float(gain)
    return out


def controlled_z(num_modes: int, mode_a: int, mode_b: int, gain: float = 1.0) -> np.ndarray:
    """CV controlled-Z with ``p_a += gain*q_b`` and ``p_b += gain*q_a``."""

    n = int(num_modes)
    a = int(mode_a)
    b = int(mode_b)
    if a == b:
        raise ValueError("controlled-Z modes must be distinct.")
    if not (0 <= a < n and 0 <= b < n):
        raise ValueError(f"mode outside 0..{n - 1}.")
    out = np.eye(2 * n)
    out[n + a, b] += float(gain)
    out[n + b, a] += float(gain)
    return validate_symplectic_qqpp(out)


def beamsplitter(num_modes: int, mode_a: int, mode_b: int, theta: float) -> np.ndarray:
    """Two-mode beamsplitter with real mixing angle ``theta`` in qqpp order."""

    n = int(num_modes)
    a = int(mode_a)
    b = int(mode_b)
    if a == b:
        raise ValueError("beamsplitter modes must be distinct.")
    if not (0 <= a < n and 0 <= b < n):
        raise ValueError(f"mode outside 0..{n - 1}.")
    cosine = float(np.cos(theta))
    sine = float(np.sin(theta))
    out = np.eye(2 * n)
    rows = [a, b, n + a, n + b]
    out[np.ix_(rows, rows)] = np.array(
        [
            [cosine, sine, 0.0, 0.0],
            [-sine, cosine, 0.0, 0.0],
            [0.0, 0.0, cosine, sine],
            [0.0, 0.0, -sine, cosine],
        ],
        dtype=float,
    )
    return out


# Explicit canonical aliases make source-level convention reviews simple.
rotation_qqpp = rotation
squeezer_qqpp = squeezer
shear_qqpp = shear
sum_gate_qqpp = sum_gate
controlled_z_qqpp = controlled_z
beamsplitter_qqpp = beamsplitter
symplectic_error = symplectic_error_qqpp
validate_symplectic = validate_symplectic_qqpp


# ---------------------------------------------------------------------------
# Historical xpxp adapters.  They intentionally retain their old layout so a
# caller has to choose an explicit conversion boundary instead of receiving a
# silently misordered matrix.
# ---------------------------------------------------------------------------

def j_matrix_xpxp(num_modes: int) -> np.ndarray:
    """Legacy interleaved symplectic form for external/historical adapters."""

    return qqpp_to_qpqp(j_matrix(int(num_modes)))


def symplectic_error_xpxp(matrix: np.ndarray) -> float:
    """Validate a legacy interleaved matrix without changing its ordering."""

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] % 2:
        raise ValueError(f"expected a square 2N by 2N matrix, got {matrix.shape}.")
    j = j_matrix_xpxp(matrix.shape[0] // 2)
    return float(np.max(np.abs(matrix.T @ j @ matrix - j))) if matrix.size else 0.0


def validate_symplectic_xpxp(matrix: np.ndarray, *, atol: float = 1e-10) -> np.ndarray:
    """Return a legacy xpxp matrix after validating it in that layout."""

    matrix = np.asarray(matrix, dtype=float)
    error = symplectic_error_xpxp(matrix)
    if error > float(atol):
        raise ValueError(f"matrix is not symplectic in legacy xpxp ordering: error={error:.3e}")
    return matrix


def rotation_xpxp(num_modes: int, mode: int, angle: float) -> np.ndarray:
    return qqpp_to_qpqp(rotation(num_modes, mode, angle))


def squeezer_xpxp(num_modes: int, mode: int, r: float) -> np.ndarray:
    return qqpp_to_qpqp(squeezer(num_modes, mode, r))


def shear_xpxp(num_modes: int, mode: int, shear: float) -> np.ndarray:
    """Legacy xpxp adapter for :func:`shear_qqpp`."""

    return qqpp_to_qpqp(shear_qqpp(num_modes, mode, shear))


def sum_gate_xpxp(num_modes: int, control: int, target: int, gain: float = 1.0) -> np.ndarray:
    return qqpp_to_qpqp(sum_gate(num_modes, control, target, gain))


def controlled_z_xpxp(num_modes: int, mode_a: int, mode_b: int, gain: float = 1.0) -> np.ndarray:
    return qqpp_to_qpqp(controlled_z(num_modes, mode_a, mode_b, gain))


def beamsplitter_xpxp(num_modes: int, mode_a: int, mode_b: int, theta: float) -> np.ndarray:
    return qqpp_to_qpqp(beamsplitter(num_modes, mode_a, mode_b, theta))


__all__ = [
    "HBAR",
    "j_matrix",
    "symplectic_error",
    "validate_symplectic",
    "rotation",
    "squeezer",
    "shear",
    "sum_gate",
    "controlled_z",
    "beamsplitter",
    "rotation_qqpp",
    "squeezer_qqpp",
    "shear_qqpp",
    "sum_gate_qqpp",
    "controlled_z_qqpp",
    "beamsplitter_qqpp",
    "symplectic_error_qqpp",
    "validate_symplectic_qqpp",
    "j_matrix_xpxp",
    "rotation_xpxp",
    "squeezer_xpxp",
    "shear_xpxp",
    "sum_gate_xpxp",
    "controlled_z_xpxp",
    "beamsplitter_xpxp",
    "symplectic_error_xpxp",
    "validate_symplectic_xpxp",
]
