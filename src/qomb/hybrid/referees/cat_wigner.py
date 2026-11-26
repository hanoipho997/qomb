"""Analytic coherent/cat oracle, independent of the theta backend.

This module is a *referee*.  It deliberately duplicates nothing from the
production path: it evaluates closed-form coherent-state algebra directly, so
that agreement with the native theta characteristic and the FFT Wigner request
is evidence rather than tautology.  Production code must not import these
closed forms as a shortcut.

Canonical convention (matching the rest of GKPTheta)
----------------------------------------------------
``[q,p]=i``, ``a=(q+i p)/sqrt(2)``, so ``|alpha>`` is centred at
``sqrt(2) (Re alpha, Im alpha)`` and

* ``chi(beta) = <psi| exp(i(beta_q q + beta_p p)) |psi>`` with
  ``exp(i beta.r) = D(lambda)``, ``lambda = (i beta_q - beta_p)/sqrt(2)``;
* ``W(r) = (2 pi)^-2 Int chi(beta) exp(-i beta.r) d^2 beta``, normalized so
  ``Int W dq dp = 1``;
* equivalently ``pi W(r) = <D(gamma) Pi D(gamma)^dagger>`` with
  ``gamma=(q+i p)/sqrt(2)`` and ``Pi=(-1)^{a^dag a}`` the photon-parity operator.

Both routes are implemented and cross-checked against each other in the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CoherentSuperposition:
    """``|psi> = sum_j coefficients[j] |alphas[j]>`` in the canonical convention."""

    alphas: tuple[complex, ...]
    coefficients: tuple[complex, ...]

    def __post_init__(self) -> None:
        alphas = tuple(complex(value) for value in self.alphas)
        coefficients = tuple(complex(value) for value in self.coefficients)
        if not alphas or len(alphas) != len(coefficients):
            raise ValueError("alphas and coefficients must be non-empty and equal length.")
        if not all(np.isfinite([value.real, value.imag]).all() for value in alphas + coefficients):
            raise ValueError("alphas and coefficients must be finite.")
        object.__setattr__(self, "alphas", alphas)
        object.__setattr__(self, "coefficients", coefficients)

    def norm_squared(self) -> float:
        total = 0.0 + 0.0j
        for c_k, a_k in zip(self.coefficients, self.alphas):
            for c_j, a_j in zip(self.coefficients, self.alphas):
                total += np.conjugate(c_k) * c_j * _coherent_overlap(a_k, a_j)
        return float(total.real)

    def normalized(self) -> CoherentSuperposition:
        scale = 1.0 / math.sqrt(self.norm_squared())
        return CoherentSuperposition(
            self.alphas, tuple(scale * value for value in self.coefficients)
        )


def _coherent_overlap(bra: complex, ket: complex) -> complex:
    """Return ``<bra|ket>`` for coherent labels."""

    return np.exp(
        -0.5 * abs(bra) ** 2 - 0.5 * abs(ket) ** 2 + np.conjugate(bra) * ket
    )


def coherent_state(alpha: complex) -> CoherentSuperposition:
    return CoherentSuperposition((complex(alpha),), (1.0 + 0.0j,))


def cat_state(alpha: complex, parity: str) -> CoherentSuperposition:
    """Return the normalized even (``'even'``) or odd (``'odd'``) cat state."""

    key = str(parity).lower()
    if key not in ("even", "odd"):
        raise ValueError("parity must be 'even' or 'odd'.")
    sign = 1.0 if key == "even" else -1.0
    return CoherentSuperposition(
        (complex(alpha), -complex(alpha)), (1.0 + 0.0j, sign + 0.0j)
    ).normalized()


def cat_normalization_squared(alpha: complex, parity: str) -> float:
    """Return ``N^2 = 2(1 +/- exp(-2|alpha|^2))`` for the unnormalized cat."""

    key = str(parity).lower()
    if key not in ("even", "odd"):
        raise ValueError("parity must be 'even' or 'odd'.")
    sign = 1.0 if key == "even" else -1.0
    return float(2.0 * (1.0 + sign * math.exp(-2.0 * abs(complex(alpha)) ** 2)))


def _displaced_coherent(lam: complex, alpha: complex) -> tuple[complex, complex]:
    """Return ``(phase, label)`` with ``D(lam)|alpha> = phase |label>``."""

    phase = np.exp(0.5 * (lam * np.conjugate(alpha) - np.conjugate(lam) * alpha))
    return complex(phase), complex(alpha + lam)


def characteristic(state: CoherentSuperposition, betas_qqpp: np.ndarray) -> np.ndarray:
    """Return ``chi(beta) = <psi|exp(i beta.r)|psi>`` on canonical ``(beta_q, beta_p)``.

    ``exp(i(beta_q q + beta_p p)) = D(lambda)`` with
    ``lambda = (i beta_q - beta_p)/sqrt(2)``, which follows from
    ``q=(a+a^dag)/sqrt(2)`` and ``p=-i(a-a^dag)/sqrt(2)``.
    """

    betas = np.asarray(betas_qqpp, dtype=float)
    if betas.ndim != 2 or betas.shape[1] != 2:
        raise ValueError(f"expected beta array of shape (K, 2), got {betas.shape}.")
    lam = (1.0j * betas[:, 0] - betas[:, 1]) / math.sqrt(2.0)
    values = np.zeros(betas.shape[0], dtype=complex)
    for c_k, a_k in zip(state.coefficients, state.alphas):
        for c_j, a_j in zip(state.coefficients, state.alphas):
            weight = np.conjugate(c_k) * c_j
            if weight == 0.0:
                continue
            phase = np.exp(0.5 * (lam * np.conjugate(a_j) - np.conjugate(lam) * a_j))
            label = a_j + lam
            overlap = np.exp(
                -0.5 * abs(a_k) ** 2
                - 0.5 * np.abs(label) ** 2
                + np.conjugate(a_k) * label
            )
            values += weight * phase * overlap
    return values


def wigner(state: CoherentSuperposition, q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Return the physical Wigner function on canonical ``(q, p)`` points.

    Uses the displaced-parity form ``pi W(r) = <D(gamma) Pi D(gamma)^dag>``
    with ``gamma=(q+i p)/sqrt(2)``.  ``Pi|mu> = |-mu>`` exactly, so every term is a
    closed-form coherent overlap.  ``Int W dq dp = 1`` for a normalized state.
    """

    q_values = np.asarray(q, dtype=float)
    p_values = np.asarray(p, dtype=float)
    if q_values.shape != p_values.shape:
        raise ValueError("q and p must have the same shape.")
    gamma = (q_values + 1.0j * p_values) / math.sqrt(2.0)
    total = np.zeros(gamma.shape, dtype=complex)
    for c_k, a_k in zip(state.coefficients, state.alphas):
        for c_j, a_j in zip(state.coefficients, state.alphas):
            weight = np.conjugate(c_k) * c_j
            if weight == 0.0:
                continue
            bra_phase = np.exp(0.5 * (-np.conjugate(gamma) * a_k + gamma * np.conjugate(a_k)))
            ket_phase = np.exp(0.5 * (-gamma * np.conjugate(a_j) + np.conjugate(gamma) * a_j))
            mu = a_k - gamma
            nu = -(a_j - gamma)
            overlap = np.exp(
                -0.5 * np.abs(mu) ** 2 - 0.5 * np.abs(nu) ** 2 + np.conjugate(mu) * nu
            )
            total += weight * bra_phase * ket_phase * overlap
    return np.asarray(total / math.pi)


def fock_vector(state: CoherentSuperposition, cutoff: int, *, renormalize: bool = True) -> np.ndarray:
    """Return the Fock-basis vector truncated at ``cutoff`` levels.

    ``<n|alpha> = exp(-|alpha|^2/2) alpha^n / sqrt(n!)``.  Truncation at the
    external backend's cutoff and renormalization there is what makes a
    fidelity comparison against a dense simulator well posed.
    """

    levels = int(cutoff)
    if levels <= 0:
        raise ValueError("cutoff must be positive.")
    vector = np.zeros(levels, dtype=complex)
    n = np.arange(levels)
    log_factorial = np.cumsum(np.concatenate(([0.0], np.log(np.arange(1, levels)))))
    for coefficient, alpha in zip(state.coefficients, state.alphas):
        value = complex(alpha)
        if value == 0.0:
            column = np.zeros(levels, dtype=complex)
            column[0] = 1.0
        else:
            log_amp = (
                -0.5 * abs(value) ** 2
                + n * np.log(complex(value))
                - 0.5 * log_factorial
            )
            column = np.exp(log_amp)
        vector += coefficient * column
    if renormalize:
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            raise ZeroDivisionError("cannot renormalize a zero truncated Fock vector.")
        vector = vector / norm
    return vector


def fidelity(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return ``|<reference|candidate>|^2`` for two normalized vectors."""

    bra = np.asarray(reference, dtype=complex).ravel()
    ket = np.asarray(candidate, dtype=complex).ravel()
    if bra.shape != ket.shape:
        raise ValueError(f"vectors must have the same shape; got {bra.shape} and {ket.shape}.")
    return float(np.abs(np.vdot(bra, ket)) ** 2)
