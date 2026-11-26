"""Finite rotation-frame representation of rational Kerr gates.

The BSBR25 Kerr gate ``U_K = exp(i*pi*n^2/8)`` is not a generic quartic
``q``-polynomial phase.  Its Fock-number phase is periodic, so it has an exact
finite Fourier expansion into Gaussian phase-space rotations.  This module
keeps that expansion explicit and contracts branch pairs with the native
finite theta backend.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from .conventions import HBAR, qpqp_to_qqpp, rescale_generator
from .gates import rotation
from .native import (
    doubled_theta_parameters,
    logsumexp_complex_flat,
    theta_partition_log_params,
    theta_planner_from_quadratic,
)
from .polynomial_phase import (
    _complex_logdet,
    _q_wavefunction_log_prefactor,
    _quadratic_from_callable,
)


def _log_weight(weight: complex) -> complex:
    value = complex(weight)
    if value == 0:
        return -np.inf + 0.0j
    return float(np.log(abs(value))) + 1.0j * float(np.angle(value))


def kerr_rotation_coefficients(power: int = 1, *, tol: float = 0.0) -> np.ndarray:
    """DFT coefficients for ``exp(i*pi*power*n^2/8)`` over ``Z_8``.

    The reconstruction convention is

    ``u_n = sum_r c_r exp(i*r*pi*n/4)``.

    The public positive ``rotation(angle)`` is used as the corresponding
    Gaussian frame for ``exp(i*angle*n)``.
    """

    m = int(power)
    n = np.arange(8, dtype=float)
    phase = np.exp(1.0j * math.pi * m * n * n / 8.0)
    coeffs = np.array(
        [
            np.sum(phase * np.exp(-2.0j * math.pi * r * n / 8.0)) / 8.0
            for r in range(8)
        ],
        dtype=complex,
    )
    if float(tol) > 0.0:
        coeffs[np.abs(coeffs) <= float(tol)] = 0.0
    return coeffs


def kerr_frame_rank(power: int = 1, *, tol: float = 1e-12) -> int:
    """Number of nonzero rotation frames in ``U_K**power``."""

    return int(np.count_nonzero(np.abs(kerr_rotation_coefficients(int(power))) > float(tol)))


def reconstruct_kerr_phase(n_values: Sequence[int], power: int = 1) -> np.ndarray:
    """Reconstruct the Kerr phase from the rotation-frame coefficients."""

    n = np.mod(np.asarray(n_values, dtype=float), 8.0)
    coeffs = kerr_rotation_coefficients(int(power))
    out = np.zeros_like(n, dtype=complex)
    for r, coeff in enumerate(coeffs):
        out += coeff * np.exp(1.0j * r * math.pi * n / 4.0)
    return out


def _atom_params_for_labels(state, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, complex]:
    labels = np.asarray(labels, dtype=complex)
    if labels.shape != (state.Xi.shape[1],):
        raise ValueError(f"expected label shape {(state.Xi.shape[1],)}, got {labels.shape}.")
    lam = np.asarray(state.a, dtype=complex) + np.asarray(state.Xi, dtype=complex) @ labels
    n_modes = len(state.a) // 2
    lam_q = lam[:n_modes]
    lam_p = lam[n_modes:]
    w_matrix = np.asarray(state._w_matrix(), dtype=complex)
    g_label = (
        state.c
        + labels @ state.ell
        + labels @ np.asarray(state.Q, dtype=complex) @ labels
    )
    beta = lam_q @ w_matrix + 1.0j / state.hbar * lam_p
    gamma = (
        g_label
        - 0.5j / state.hbar * np.sum(lam_p * lam_q)
        - 0.5 * (lam_q @ w_matrix @ lam_q)
    )
    return lam_q, np.asarray(beta, dtype=complex), complex(gamma)


def _cross_pair_log(bra, ket, doubled_labels: np.ndarray, beta_qqpp: np.ndarray) -> complex:
    ket_labels = np.asarray(doubled_labels[0::2], dtype=complex)
    bra_labels = np.asarray(doubled_labels[1::2], dtype=complex)
    _ket_q, ket_beta, ket_gamma = _atom_params_for_labels(ket, ket_labels)
    _bra_q, bra_beta, bra_gamma = _atom_params_for_labels(bra, bra_labels)

    beta = np.asarray(beta_qqpp, dtype=complex)
    n_modes = len(ket.a) // 2
    beta_q = beta[:n_modes]
    beta_p = beta[n_modes:]
    delta = ket.hbar * beta_p
    ket_alpha = np.asarray(ket._w_matrix(), dtype=complex)
    bra_alpha = np.asarray(bra._w_matrix(), dtype=complex)
    precision = ket_alpha + np.conjugate(bra_alpha)

    ket_shift_const = ket_beta @ delta - 0.5 * (delta @ ket_alpha @ delta)
    midpoint_phase = 1.0j * (beta_q @ delta) / 2.0
    const = (
        np.conjugate(bra_gamma)
        + ket_gamma
        + _q_wavefunction_log_prefactor(bra)
        + _q_wavefunction_log_prefactor(ket)
        + ket_shift_const
        + midpoint_phase
    )
    linear = np.conjugate(bra_beta) + ket_beta - ket_alpha @ delta + 1.0j * beta_q

    logdet = _complex_logdet(precision)
    gaussian_area = 0.5 * len(beta_q) * np.log(2.0 * np.pi) - 0.5 * logdet
    solved = np.linalg.solve(precision, linear)
    return complex(const + gaussian_area + 0.5 * (linear @ solved))


def _validate_cross_inputs(bra, ket, beta_qqpp: np.ndarray) -> None:
    if bra.pins or ket.pins:
        raise NotImplementedError("Kerr frame overlaps currently support unpinned descriptors only.")
    if abs(float(bra.hbar) - float(ket.hbar)) > 1e-12:
        raise ValueError("bra and ket descriptors must have the same hbar.")
    if len(bra.a) != len(ket.a):
        raise ValueError("bra and ket descriptors must have the same number of modes.")
    if bra.Xi.shape[1] != ket.Xi.shape[1] or tuple(bra.kmax) != tuple(ket.kmax):
        raise NotImplementedError("cross theta currently assumes matching label boxes.")
    if np.asarray(beta_qqpp).shape != np.asarray(ket.a).shape:
        raise ValueError(f"expected beta shape {np.asarray(ket.a).shape}, got {np.asarray(beta_qqpp).shape}.")


def weyl_beta_to_displacement(beta_qqpp: Sequence[float], *, hbar: float = HBAR) -> np.ndarray:
    """Convert a canonical Weyl generator to the descriptor displacement convention."""

    beta = np.asarray(beta_qqpp, dtype=float)
    if beta.ndim != 1 or beta.shape[0] % 2:
        raise ValueError("beta_qqpp must be a one-dimensional qqpp vector.")
    n_modes = beta.shape[0] // 2
    delta = np.zeros_like(beta, dtype=float)
    delta[:n_modes] = -float(hbar) * beta[n_modes:]
    delta[n_modes:] = float(hbar) * beta[:n_modes]
    return delta


def beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2: Sequence[float]) -> np.ndarray:
    """Convert one historical hbar=2/xpxp Weyl generator to public qqpp."""

    return qpqp_to_qqpp(
        rescale_generator(
            np.asarray(beta_xpxp_hbar2, dtype=float), hbar_from=2.0, hbar_to=HBAR
        )
    )


def weyl_beta_xpxp_hbar2_to_displacement_qqpp(beta_xpxp_hbar2: Sequence[float]) -> np.ndarray:
    """Convert one historical hbar=2/xpxp Weyl probe to a public displacement."""

    beta = beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2)
    return weyl_beta_to_displacement(beta, hbar=HBAR)


def cross_gaussian_comb_log(bra, ket, beta_qqpp: Sequence[float] | None = None) -> complex:
    """Native theta log of ``<bra|exp(i beta.r)|ket>`` for two pure combs."""

    beta = np.zeros_like(np.asarray(ket.a, dtype=float), dtype=complex) if beta_qqpp is None else np.asarray(beta_qqpp, dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    params = doubled_theta_parameters(ket)
    const, linear, quad = _quadratic_from_callable(
        params.num_vars,
        lambda z: _cross_pair_log(bra, ket, z, beta),
    )
    return complex(theta_partition_log_params(params, const, linear, quad, return_stats=False))


def direct_cross_gaussian_comb_log(bra, ket, beta_qqpp: Sequence[float] | None = None) -> complex:
    """Direct finite-label referee for ``cross_gaussian_comb_log``."""

    beta = np.zeros_like(np.asarray(ket.a, dtype=float), dtype=complex) if beta_qqpp is None else np.asarray(beta_qqpp, dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    labels = ket._k_grid()
    terms = []
    for ket_label in labels:
        for bra_label in labels:
            doubled = np.empty(2 * labels.shape[1], dtype=float)
            doubled[0::2] = ket_label
            doubled[1::2] = bra_label
            terms.append(_cross_pair_log(bra, ket, doubled, beta))
    return logsumexp_complex_flat(np.asarray(terms, dtype=complex))


def cross_gaussian_comb_log_xpxp_hbar2(
    bra,
    ket,
    beta_xpxp_hbar2: Sequence[float] | None = None,
) -> complex:
    """Historical hbar=2/xpxp adapter for :func:`cross_gaussian_comb_log`."""

    beta = None if beta_xpxp_hbar2 is None else beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2)
    return cross_gaussian_comb_log(bra, ket, beta)


def direct_cross_gaussian_comb_log_xpxp_hbar2(
    bra,
    ket,
    beta_xpxp_hbar2: Sequence[float] | None = None,
) -> complex:
    """Historical hbar=2/xpxp adapter for the direct cross-overlap referee."""

    beta = None if beta_xpxp_hbar2 is None else beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2)
    return direct_cross_gaussian_comb_log(bra, ket, beta)


def _annihilation_affine(state, labels: np.ndarray, mode: int) -> tuple[np.ndarray, complex]:
    """Return ``v, c`` with ``a_mode psi(q) = (v.q + c) psi(q)``."""

    n_modes = len(state.a) // 2
    mode = int(mode)
    if not 0 <= mode < n_modes:
        raise ValueError(f"mode {mode} outside 0..{n_modes - 1}.")
    _lam_q, beta, _gamma = _atom_params_for_labels(state, labels)
    alpha = np.asarray(state._w_matrix(), dtype=complex)
    unit = np.zeros(n_modes, dtype=complex)
    unit[mode] = 1.0
    scale = math.sqrt(2.0 * float(state.hbar))
    vector = (unit - float(state.hbar) * alpha[mode, :]) / scale
    const = float(state.hbar) * beta[mode] / scale
    return np.asarray(vector, dtype=complex), complex(const)


def _cross_pair_mean_cov(
    bra,
    ket,
    doubled_labels: np.ndarray,
    beta_qqpp: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    ket_labels = np.asarray(doubled_labels[0::2], dtype=complex)
    bra_labels = np.asarray(doubled_labels[1::2], dtype=complex)
    _ket_q, ket_beta, _ket_gamma = _atom_params_for_labels(ket, ket_labels)
    _bra_q, bra_beta, _bra_gamma = _atom_params_for_labels(bra, bra_labels)
    beta = np.zeros_like(np.asarray(ket.a, dtype=float), dtype=complex) if beta_qqpp is None else np.asarray(beta_qqpp, dtype=complex)
    if beta.shape != np.asarray(ket.a).shape:
        raise ValueError(f"expected beta shape {np.asarray(ket.a).shape}, got {beta.shape}.")
    n_modes = len(ket.a) // 2
    beta_q = beta[:n_modes]
    beta_p = beta[n_modes:]
    delta = ket.hbar * beta_p
    ket_alpha = np.asarray(ket._w_matrix(), dtype=complex)
    bra_alpha = np.asarray(bra._w_matrix(), dtype=complex)
    precision = ket_alpha + np.conjugate(bra_alpha)
    linear = np.conjugate(bra_beta) + ket_beta - ket_alpha @ delta + 1.0j * beta_q
    cov = np.linalg.inv(precision)
    mean = cov @ linear
    return np.asarray(mean, dtype=complex), np.asarray(cov, dtype=complex)


def _annihilation_pair_prefactor(
    bra,
    ket,
    doubled_labels: np.ndarray,
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = None,
) -> complex:
    """Gaussian expectation of requested annihilation affine prefactors."""

    if bra_mode is None and ket_mode is None:
        return 1.0 + 0.0j
    ket_labels = np.asarray(doubled_labels[0::2], dtype=complex)
    bra_labels = np.asarray(doubled_labels[1::2], dtype=complex)
    mean, cov = _cross_pair_mean_cov(bra, ket, doubled_labels)

    ket_vector = ket_const = None
    if ket_mode is not None:
        ket_vector, ket_const = _annihilation_affine(ket, ket_labels, int(ket_mode))
    bra_vector = bra_const = None
    if bra_mode is not None:
        raw_vector, raw_const = _annihilation_affine(bra, bra_labels, int(bra_mode))
        bra_vector = np.conjugate(raw_vector)
        bra_const = np.conjugate(raw_const)

    if bra_mode is None:
        return complex(ket_vector @ mean + ket_const)
    if ket_mode is None:
        return complex(bra_vector @ mean + bra_const)
    bra_mean = bra_vector @ mean + bra_const
    ket_mean = ket_vector @ mean + ket_const
    return complex(bra_mean * ket_mean + bra_vector @ cov @ ket_vector)


def _clean_polynomial(poly: dict[tuple[int, ...], complex], *, atol: float = 1e-13) -> dict[tuple[int, ...], complex]:
    return {exp: complex(coeff) for exp, coeff in poly.items() if abs(coeff) > float(atol)}


def _zero_exponent(num_vars: int) -> tuple[int, ...]:
    return tuple(0 for _ in range(int(num_vars)))


def _poly_add(*polys: dict[tuple[int, ...], complex]) -> dict[tuple[int, ...], complex]:
    out: dict[tuple[int, ...], complex] = {}
    for poly in polys:
        for exp, coeff in poly.items():
            out[exp] = out.get(exp, 0.0 + 0.0j) + complex(coeff)
    return _clean_polynomial(out)


def _poly_scale(poly: dict[tuple[int, ...], complex], scale: complex) -> dict[tuple[int, ...], complex]:
    value = complex(scale)
    if value == 0:
        return {}
    return _clean_polynomial({exp: value * coeff for exp, coeff in poly.items()})


def _poly_mul(a: dict[tuple[int, ...], complex], b: dict[tuple[int, ...], complex]) -> dict[tuple[int, ...], complex]:
    if not a or not b:
        return {}
    out: dict[tuple[int, ...], complex] = {}
    for exp_a, coeff_a in a.items():
        for exp_b, coeff_b in b.items():
            exp = tuple(int(x) + int(y) for x, y in zip(exp_a, exp_b))
            out[exp] = out.get(exp, 0.0 + 0.0j) + coeff_a * coeff_b
    return _clean_polynomial(out)


def _poly_shift(poly: dict[tuple[int, ...], complex], shift: np.ndarray) -> dict[tuple[int, ...], complex]:
    """Return ``P(q + shift)`` for a multivariate q-polynomial."""

    if not poly:
        return {}
    delta = np.asarray(shift, dtype=complex)
    n = len(next(iter(poly)))
    if delta.shape != (n,):
        raise ValueError(f"expected shift shape {(n,)}, got {delta.shape}.")
    out: dict[tuple[int, ...], complex] = {}
    for exp, coeff in poly.items():
        term: dict[tuple[int, ...], complex] = {_zero_exponent(n): complex(coeff)}
        for axis, power in enumerate(exp):
            factor: dict[tuple[int, ...], complex] = {}
            for q_power in range(int(power) + 1):
                work = [0 for _ in range(n)]
                work[axis] = q_power
                factor[tuple(work)] = (
                    math.comb(int(power), q_power)
                    * (delta[axis] ** (int(power) - q_power))
                )
            term = _poly_mul(term, factor)
        out = _poly_add(out, term)
    return _clean_polynomial(out)


def _poly_derivative(poly: dict[tuple[int, ...], complex], axis: int) -> dict[tuple[int, ...], complex]:
    out: dict[tuple[int, ...], complex] = {}
    axis = int(axis)
    for exp, coeff in poly.items():
        power = int(exp[axis])
        if power == 0:
            continue
        work = list(exp)
        work[axis] -= 1
        out[tuple(work)] = out.get(tuple(work), 0.0 + 0.0j) + power * coeff
    return _clean_polynomial(out)


def _poly_mul_linear(
    poly: dict[tuple[int, ...], complex],
    vector: np.ndarray,
    const: complex,
) -> dict[tuple[int, ...], complex]:
    if not poly:
        return {}
    n = len(next(iter(poly)))
    out = _poly_scale(poly, const)
    for axis, coeff in enumerate(np.asarray(vector, dtype=complex)):
        if abs(coeff) == 0.0:
            continue
        term: dict[tuple[int, ...], complex] = {}
        for exp, value in poly.items():
            work = list(exp)
            work[axis] += 1
            term[tuple(work)] = term.get(tuple(work), 0.0 + 0.0j) + coeff * value
        out = _poly_add(out, term)
    if n != len(np.asarray(vector)):
        raise ValueError("linear multiplier dimension mismatch.")
    return out


def _poly_eval(poly: dict[tuple[int, ...], complex], point: np.ndarray) -> complex:
    z = np.asarray(point, dtype=complex)
    total = 0.0 + 0.0j
    for exp, coeff in poly.items():
        monomial = 1.0 + 0.0j
        for value, power in zip(z, exp):
            if power:
                monomial *= value ** int(power)
        total += coeff * monomial
    return complex(total)


def _total_degree_exponents(num_vars: int, degree: int) -> list[tuple[int, ...]]:
    n = int(num_vars)
    d = int(degree)
    if n == 0:
        return [()]
    out: list[tuple[int, ...]] = []

    def rec(prefix: list[int], remaining_vars: int, remaining_degree: int) -> None:
        if remaining_vars == 1:
            for power in range(remaining_degree + 1):
                out.append(tuple(prefix + [power]))
            return
        for power in range(remaining_degree + 1):
            rec(prefix + [power], remaining_vars - 1, remaining_degree - power)

    rec([], n, d)
    return out


def _polynomial_from_callable_total_degree(
    num_vars: int,
    degree: int,
    func: Callable[[np.ndarray], complex],
    *,
    residual_rtol: float = 1e-8,
) -> dict[tuple[int, ...], complex]:
    """Recover a total-degree polynomial from exact point evaluations."""

    n = int(num_vars)
    d = int(degree)
    if d < 0:
        raise ValueError("degree must be nonnegative.")
    if n == 0:
        return {(): complex(func(np.zeros(0, dtype=float)))}

    exponents = _total_degree_exponents(n, d)
    values_1d = np.arange(d + 1, dtype=float)
    points = np.asarray(list(product(values_1d, repeat=n)), dtype=float)
    design = np.empty((len(points), len(exponents)), dtype=complex)
    for col, exp in enumerate(exponents):
        monomial = np.ones(len(points), dtype=complex)
        for axis, power in enumerate(exp):
            if power:
                monomial *= points[:, axis] ** int(power)
        design[:, col] = monomial
    values = np.asarray([complex(func(point)) for point in points], dtype=complex)
    coeffs, *_ = np.linalg.lstsq(design, values, rcond=None)
    fitted = design @ coeffs
    residual = float(np.max(np.abs(fitted - values))) if len(values) else 0.0
    scale = max(1.0, float(np.max(np.abs(values))) if len(values) else 1.0)
    if residual > float(residual_rtol) * scale:
        raise ValueError(f"polynomial prefactor fit residual {residual:.3e} exceeds tolerance.")
    return _clean_polynomial({exp: coeff for exp, coeff in zip(exponents, coeffs)})


def _annihilation_q_polynomial(
    state,
    labels: np.ndarray,
    *,
    mode: int,
    power: int,
) -> dict[tuple[int, ...], complex]:
    """Polynomial ``P(q)`` such that ``a_mode**power psi = P(q) psi``."""

    n_modes = len(state.a) // 2
    mode = int(mode)
    power = int(power)
    if power < 0:
        raise ValueError("annihilation power must be nonnegative.")
    if not 0 <= mode < n_modes:
        raise ValueError(f"mode {mode} outside 0..{n_modes - 1}.")

    poly: dict[tuple[int, ...], complex] = {_zero_exponent(n_modes): 1.0 + 0.0j}
    derivative_scale = float(state.hbar) / math.sqrt(2.0 * float(state.hbar))
    for _ in range(power):
        vector, const = _annihilation_affine(state, labels, mode)
        multiplied = _poly_mul_linear(poly, vector, const)
        differentiated = _poly_scale(_poly_derivative(poly, mode), derivative_scale)
        poly = _poly_add(multiplied, differentiated)
    return poly


def _gaussian_monomial_moment(
    exponent: tuple[int, ...],
    mean: np.ndarray,
    cov: np.ndarray,
    memo: dict[tuple[int, ...], complex],
) -> complex:
    if exponent in memo:
        return memo[exponent]
    if sum(exponent) == 0:
        memo[exponent] = 1.0 + 0.0j
        return memo[exponent]

    axis = next(idx for idx, power in enumerate(exponent) if power)
    reduced = list(exponent)
    reduced[axis] -= 1
    reduced_exp = tuple(reduced)
    value = mean[axis] * _gaussian_monomial_moment(reduced_exp, mean, cov, memo)
    for other_axis, count in enumerate(reduced):
        if count == 0:
            continue
        work = list(reduced)
        work[other_axis] -= 1
        value += count * cov[axis, other_axis] * _gaussian_monomial_moment(tuple(work), mean, cov, memo)
    memo[exponent] = complex(value)
    return memo[exponent]


def _gaussian_qpoly_expectation(
    poly: dict[tuple[int, ...], complex],
    mean: np.ndarray,
    cov: np.ndarray,
) -> complex:
    memo: dict[tuple[int, ...], complex] = {}
    total = 0.0 + 0.0j
    for exp, coeff in poly.items():
        total += coeff * _gaussian_monomial_moment(exp, mean, cov, memo)
    return complex(total)


def _effective_annihilation_power(mode: int | None, power: int) -> tuple[int | None, int]:
    if mode is None:
        if int(power) != 0:
            raise ValueError("annihilation mode cannot be None when power is nonzero.")
        return None, 0
    power = int(power)
    if power < 0:
        raise ValueError("annihilation power must be nonnegative.")
    return int(mode), power


def _annihilation_power_pair_prefactor(
    bra,
    ket,
    doubled_labels: np.ndarray,
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> complex:
    """Gaussian expectation of repeated annihilation-polynomial prefactors."""

    bra_mode, bra_power = _effective_annihilation_power(bra_mode, bra_power)
    ket_mode, ket_power = _effective_annihilation_power(ket_mode, ket_power)
    if bra_power == 0 and ket_power == 0:
        return 1.0 + 0.0j

    ket_labels = np.asarray(doubled_labels[0::2], dtype=complex)
    bra_labels = np.asarray(doubled_labels[1::2], dtype=complex)
    mean, cov = _cross_pair_mean_cov(bra, ket, doubled_labels)
    n_modes = len(mean)
    qpoly: dict[tuple[int, ...], complex] = {_zero_exponent(n_modes): 1.0 + 0.0j}
    if bra_power:
        bra_poly = _annihilation_q_polynomial(bra, bra_labels, mode=int(bra_mode), power=bra_power)
        bra_poly = {exp: np.conjugate(coeff) for exp, coeff in bra_poly.items()}
        qpoly = _poly_mul(qpoly, bra_poly)
    if ket_power:
        ket_poly = _annihilation_q_polynomial(ket, ket_labels, mode=int(ket_mode), power=ket_power)
        qpoly = _poly_mul(qpoly, ket_poly)
    return _gaussian_qpoly_expectation(qpoly, mean, cov)


def _annihilation_power_weyl_pair_prefactor(
    bra,
    ket,
    doubled_labels: np.ndarray,
    beta_qqpp: Sequence[float],
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> complex:
    """Gaussian expectation for ``<a^m bra|W(beta)|a^n ket>`` pair terms."""

    bra_mode, bra_power = _effective_annihilation_power(bra_mode, bra_power)
    ket_mode, ket_power = _effective_annihilation_power(ket_mode, ket_power)
    if bra_power == 0 and ket_power == 0:
        return 1.0 + 0.0j

    beta = np.asarray(beta_qqpp, dtype=complex)
    if beta.shape != np.asarray(ket.a).shape:
        raise ValueError(f"expected beta shape {np.asarray(ket.a).shape}, got {beta.shape}.")
    delta_q = float(ket.hbar) * beta[len(ket.a) // 2 :]
    ket_labels = np.asarray(doubled_labels[0::2], dtype=complex)
    bra_labels = np.asarray(doubled_labels[1::2], dtype=complex)
    mean, cov = _cross_pair_mean_cov(bra, ket, doubled_labels, beta)
    n_modes = len(mean)
    qpoly: dict[tuple[int, ...], complex] = {_zero_exponent(n_modes): 1.0 + 0.0j}
    if bra_power:
        bra_poly = _annihilation_q_polynomial(bra, bra_labels, mode=int(bra_mode), power=bra_power)
        bra_poly = {exp: np.conjugate(coeff) for exp, coeff in bra_poly.items()}
        qpoly = _poly_mul(qpoly, bra_poly)
    if ket_power:
        ket_poly = _annihilation_q_polynomial(ket, ket_labels, mode=int(ket_mode), power=ket_power)
        ket_poly = _poly_shift(ket_poly, delta_q)
        qpoly = _poly_mul(qpoly, ket_poly)
    return _gaussian_qpoly_expectation(qpoly, mean, cov)


def _annihilation_prefactor_polynomial(
    bra,
    ket,
    *,
    num_vars: int,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> dict[tuple[int, ...], complex]:
    bra_mode, bra_power = _effective_annihilation_power(bra_mode, bra_power)
    ket_mode, ket_power = _effective_annihilation_power(ket_mode, ket_power)
    degree = int(bra_power + ket_power)
    return _polynomial_from_callable_total_degree(
        int(num_vars),
        degree,
        lambda z: _annihilation_power_pair_prefactor(
            bra,
            ket,
            z,
            bra_mode=bra_mode,
            ket_mode=ket_mode,
            bra_power=bra_power,
            ket_power=ket_power,
        ),
    )


def _annihilation_weyl_prefactor_polynomial(
    bra,
    ket,
    beta_qqpp: Sequence[float],
    *,
    num_vars: int,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> dict[tuple[int, ...], complex]:
    bra_mode, bra_power = _effective_annihilation_power(bra_mode, bra_power)
    ket_mode, ket_power = _effective_annihilation_power(ket_mode, ket_power)
    degree = int(bra_power + ket_power)
    beta = np.asarray(beta_qqpp, dtype=complex)
    return _polynomial_from_callable_total_degree(
        int(num_vars),
        degree,
        lambda z: _annihilation_power_weyl_pair_prefactor(
            bra,
            ket,
            z,
            beta,
            bra_mode=bra_mode,
            ket_mode=ket_mode,
            bra_power=bra_power,
            ket_power=ket_power,
        ),
    )


def _theta_factor_slices(params) -> list[slice]:
    out: list[slice] = []
    pos = 0
    for factor in params.factors:
        stop = pos + factor.shape[1]
        out.append(slice(pos, stop))
        pos = stop
    return out


def _contract_planner_with_unary_multipliers(
    planner,
    unary_multipliers: list[np.ndarray],
    *,
    order: list[int],
) -> complex:
    domain_sizes = planner.domain_sizes
    factors: list[tuple[tuple[int, ...], np.ndarray]] = []
    log_scale = 0.0
    for idx, log_unary in enumerate(planner.unary_logs):
        multiplier = np.asarray(unary_multipliers[idx], dtype=complex)
        if multiplier.shape != np.asarray(log_unary).shape:
            raise ValueError("unary multiplier shape mismatch.")
        nonzero = np.abs(multiplier) > 0.0
        if not np.any(nonzero):
            return 0.0 + 0.0j
        local_scale = float(np.max(np.asarray(log_unary).real[nonzero] + np.log(np.abs(multiplier[nonzero]))))
        values = np.zeros_like(multiplier, dtype=complex)
        values[nonzero] = np.exp(np.asarray(log_unary)[nonzero] - local_scale) * multiplier[nonzero]
        factors.append(((idx,), values))
        log_scale += local_scale

    for (i, j), log_pair in planner.pair_logs.items():
        local_scale = float(np.max(np.asarray(log_pair).real))
        factors.append(((i, j), np.exp(np.asarray(log_pair) - local_scale)))
        log_scale += local_scale

    for variable in order:
        involved = [(scope, values) for scope, values in factors if variable in scope]
        factors = [(scope, values) for scope, values in factors if variable not in scope]
        if not involved:
            continue
        union_scope = tuple(sorted(set().union(*(scope for scope, _values in involved))))
        tensor = np.ones([domain_sizes[v] for v in union_scope], dtype=complex)
        for scope, values in involved:
            tensor *= planner._broadcast(values, scope, union_scope, domain_sizes)
        axis = union_scope.index(variable)
        reduced = np.sum(tensor, axis=axis)
        scale = float(np.max(np.abs(reduced))) if np.size(reduced) else 0.0
        if scale == 0.0 or not np.isfinite(scale):
            return 0.0 + 0.0j
        new_scope = tuple(v for v in union_scope if v != variable)
        factors.append((new_scope, reduced / scale))
        log_scale += float(np.log(scale))

    scaled_sum = 1.0 + 0.0j
    for scope, values in factors:
        scaled_sum *= np.sum(values) if scope else complex(np.asarray(values).reshape(()))
    if scaled_sum == 0:
        return 0.0 + 0.0j
    return complex(np.exp(planner.const + log_scale) * scaled_sum)


def _theta_polynomial_prefactor_sum(
    params,
    const: complex,
    linear: np.ndarray,
    quad: np.ndarray,
    polynomial: dict[tuple[int, ...], complex],
) -> complex:
    """Contract ``sum_z P(z) exp(c + l.z + z.Q.z)`` for polynomial ``P``."""

    if not polynomial:
        return 0.0 + 0.0j
    planner = theta_planner_from_quadratic(params, const, linear, quad)
    order, _order_stats = planner.elimination_order()
    slices = _theta_factor_slices(params)
    total = 0.0 + 0.0j
    for exp, coeff in polynomial.items():
        if abs(coeff) == 0.0:
            continue
        multipliers: list[np.ndarray] = []
        for factor, sl in zip(params.factors, slices):
            powers = exp[sl]
            local = np.ones(len(factor), dtype=complex)
            for axis, power in enumerate(powers):
                if power:
                    local *= np.asarray(factor[:, axis], dtype=complex) ** int(power)
            multipliers.append(local)
        total += coeff * _contract_planner_with_unary_multipliers(planner, multipliers, order=order)
    return complex(total)


def _shifted_partition_value(
    params,
    const: complex,
    linear: np.ndarray,
    quad: np.ndarray,
    shift: np.ndarray,
) -> complex:
    log_value = theta_partition_log_params(params, const, linear + shift, quad, return_stats=False)
    return complex(np.exp(log_value))


def _theta_quadratic_prefactor_sum(
    params,
    const: complex,
    linear: np.ndarray,
    quad: np.ndarray,
    pref_const: complex,
    pref_linear: np.ndarray,
    pref_quad: np.ndarray,
    *,
    finite_difference_step: float = 1e-4,
) -> complex:
    """Contract ``sum_z P(z) exp(c + l.z + z.Q.z)`` for quadratic ``P``."""

    n = int(params.num_vars)
    h = float(finite_difference_step)
    if h <= 0.0:
        raise ValueError("finite_difference_step must be positive.")
    zero_shift = np.zeros(n, dtype=complex)
    z0 = _shifted_partition_value(params, const, linear, quad, zero_shift)
    if n == 0:
        return complex(pref_const * z0)

    first = np.zeros(n, dtype=complex)
    second = np.zeros((n, n), dtype=complex)
    basis = np.eye(n, dtype=complex)
    plus: list[complex] = []
    minus: list[complex] = []
    for i in range(n):
        zp = _shifted_partition_value(params, const, linear, quad, h * basis[i])
        zm = _shifted_partition_value(params, const, linear, quad, -h * basis[i])
        plus.append(zp)
        minus.append(zm)
        first[i] = (zp - zm) / (2.0 * h)
        second[i, i] = (zp - 2.0 * z0 + zm) / (h * h)
    for i in range(n):
        for j in range(i + 1, n):
            zpp = _shifted_partition_value(params, const, linear, quad, h * (basis[i] + basis[j]))
            zpm = _shifted_partition_value(params, const, linear, quad, h * basis[i] - h * basis[j])
            zmp = _shifted_partition_value(params, const, linear, quad, -h * basis[i] + h * basis[j])
            zmm = _shifted_partition_value(params, const, linear, quad, -h * (basis[i] + basis[j]))
            value = (zpp - zpm - zmp + zmm) / (4.0 * h * h)
            second[i, j] = value
            second[j, i] = value
    return complex(pref_const * z0 + pref_linear @ first + np.sum(pref_quad * second))


def cross_annihilation_overlap(
    bra,
    ket,
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    finite_difference_step: float = 1e-4,
) -> complex:
    """Theta contraction of ``<a_bra bra|a_ket ket>`` style overlaps.

    ``bra_mode=None, ket_mode=m`` gives ``<bra|a_m|ket>``.
    ``bra_mode=m, ket_mode=n`` gives ``<a_m bra|a_n ket>``.
    """

    _ = finite_difference_step
    return cross_annihilation_power_overlap(
        bra,
        ket,
        bra_mode=bra_mode,
        ket_mode=ket_mode,
        bra_power=0 if bra_mode is None else 1,
        ket_power=0 if ket_mode is None else 1,
    )


def cross_annihilation_power_overlap(
    bra,
    ket,
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> complex:
    """Theta contraction of ``<a^bra_power bra|a^ket_power ket>`` overlaps."""

    beta = np.zeros_like(np.asarray(ket.a, dtype=float), dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    if all(int(kmax) == 0 for kmax in ket.kmax):
        doubled = np.zeros(2 * ket.Xi.shape[1], dtype=float)
        prefactor = _annihilation_power_pair_prefactor(
            bra,
            ket,
            doubled,
            bra_mode=bra_mode,
            ket_mode=ket_mode,
            bra_power=bra_power,
            ket_power=ket_power,
        )
        if prefactor == 0:
            return 0.0 + 0.0j
        return complex(prefactor * np.exp(_cross_pair_log(bra, ket, doubled, beta)))
    params = doubled_theta_parameters(ket)
    const, linear, quad = _quadratic_from_callable(
        params.num_vars,
        lambda z: _cross_pair_log(bra, ket, z, beta),
    )
    prefactor = _annihilation_prefactor_polynomial(
        bra,
        ket,
        num_vars=params.num_vars,
        bra_mode=bra_mode,
        ket_mode=ket_mode,
        bra_power=bra_power,
        ket_power=ket_power,
    )
    return _theta_polynomial_prefactor_sum(
        params,
        const,
        linear,
        quad,
        prefactor,
    )


def cross_annihilation_power_weyl_overlap(
    bra,
    ket,
    beta_qqpp: Sequence[float],
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> complex:
    """Theta contraction of ``<a^bra_power bra|W(beta)|a^ket_power ket>``."""

    beta = np.asarray(beta_qqpp, dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    if all(int(kmax) == 0 for kmax in ket.kmax):
        doubled = np.zeros(2 * ket.Xi.shape[1], dtype=float)
        prefactor = _annihilation_power_weyl_pair_prefactor(
            bra,
            ket,
            doubled,
            beta,
            bra_mode=bra_mode,
            ket_mode=ket_mode,
            bra_power=bra_power,
            ket_power=ket_power,
        )
        if prefactor == 0:
            return 0.0 + 0.0j
        return complex(prefactor * np.exp(_cross_pair_log(bra, ket, doubled, beta)))
    params = doubled_theta_parameters(ket)
    const, linear, quad = _quadratic_from_callable(
        params.num_vars,
        lambda z: _cross_pair_log(bra, ket, z, beta),
    )
    prefactor = _annihilation_weyl_prefactor_polynomial(
        bra,
        ket,
        beta,
        num_vars=params.num_vars,
        bra_mode=bra_mode,
        ket_mode=ket_mode,
        bra_power=bra_power,
        ket_power=ket_power,
    )
    return _theta_polynomial_prefactor_sum(
        params,
        const,
        linear,
        quad,
        prefactor,
    )


def direct_cross_annihilation_overlap(
    bra,
    ket,
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
) -> complex:
    """Direct finite-label referee for ``cross_annihilation_overlap``."""

    return direct_cross_annihilation_power_overlap(
        bra,
        ket,
        bra_mode=bra_mode,
        ket_mode=ket_mode,
        bra_power=0 if bra_mode is None else 1,
        ket_power=0 if ket_mode is None else 1,
    )


def direct_cross_annihilation_power_overlap(
    bra,
    ket,
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> complex:
    """Direct finite-label referee for ``cross_annihilation_power_overlap``."""

    beta = np.zeros_like(np.asarray(ket.a, dtype=float), dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    labels = ket._k_grid()
    terms = []
    for ket_label in labels:
        for bra_label in labels:
            doubled = np.empty(2 * labels.shape[1], dtype=float)
            doubled[0::2] = ket_label
            doubled[1::2] = bra_label
            prefactor = _annihilation_power_pair_prefactor(
                bra,
                ket,
                doubled,
                bra_mode=bra_mode,
                ket_mode=ket_mode,
                bra_power=bra_power,
                ket_power=ket_power,
            )
            if prefactor == 0:
                continue
            terms.append(_cross_pair_log(bra, ket, doubled, beta) + _log_weight(prefactor))
    if not terms:
        return 0.0 + 0.0j
    return complex(np.exp(logsumexp_complex_flat(np.asarray(terms, dtype=complex))))


def direct_cross_annihilation_power_weyl_overlap(
    bra,
    ket,
    beta_qqpp: Sequence[float],
    *,
    bra_mode: int | None = None,
    ket_mode: int | None = 0,
    bra_power: int = 0,
    ket_power: int = 1,
) -> complex:
    """Direct finite-label referee for ``cross_annihilation_power_weyl_overlap``."""

    beta = np.asarray(beta_qqpp, dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    labels = ket._k_grid()
    terms = []
    for ket_label in labels:
        for bra_label in labels:
            doubled = np.empty(2 * labels.shape[1], dtype=float)
            doubled[0::2] = ket_label
            doubled[1::2] = bra_label
            prefactor = _annihilation_power_weyl_pair_prefactor(
                bra,
                ket,
                doubled,
                beta,
                bra_mode=bra_mode,
                ket_mode=ket_mode,
                bra_power=bra_power,
                ket_power=ket_power,
            )
            if prefactor == 0:
                continue
            terms.append(_cross_pair_log(bra, ket, doubled, beta) + _log_weight(prefactor))
    if not terms:
        return 0.0 + 0.0j
    return complex(np.exp(logsumexp_complex_flat(np.asarray(terms, dtype=complex))))


def cross_annihilation_power_weyl_overlap_xpxp_hbar2(
    bra,
    ket,
    beta_xpxp_hbar2: Sequence[float],
    **kwargs,
) -> complex:
    """Historical hbar=2/xpxp adapter for the theta Weyl-annihilation overlap."""

    return cross_annihilation_power_weyl_overlap(
        bra, ket, beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2), **kwargs
    )


def direct_cross_annihilation_power_weyl_overlap_xpxp_hbar2(
    bra,
    ket,
    beta_xpxp_hbar2: Sequence[float],
    **kwargs,
) -> complex:
    """Historical hbar=2/xpxp adapter for the direct Weyl-annihilation referee."""

    return direct_cross_annihilation_power_weyl_overlap(
        bra, ket, beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2), **kwargs
    )


def photon_number_expectation(descriptor, *, mode: int = 0, normalize: bool = True) -> complex:
    """Return ``<a_mode^dag a_mode>`` for a pure comb descriptor."""

    value = cross_annihilation_overlap(descriptor, descriptor, bra_mode=int(mode), ket_mode=int(mode))
    if normalize:
        value /= np.exp(cross_gaussian_comb_log(descriptor, descriptor))
    return complex(value)


@dataclass(frozen=True)
class KerrFrame:
    """One Gaussian-rotation branch in a finite Kerr frame expansion."""

    weight: complex
    descriptor: object
    angle: float


@dataclass(frozen=True)
class MultiFrameCombState:
    """Finite coherent sum of rotated ``PureCombState`` descriptors."""

    frames: tuple[KerrFrame, ...]
    label: str = "multi-frame-comb"

    @classmethod
    def single(cls, descriptor, *, weight: complex = 1.0 + 0.0j, label: str = "single-frame") -> MultiFrameCombState:
        return cls((KerrFrame(complex(weight), copy.deepcopy(descriptor), 0.0),), label=label)

    @classmethod
    def from_kerr(
        cls,
        descriptor,
        *,
        mode: int = 0,
        power: int = 1,
        tol: float = 1e-12,
        label: str | None = None,
    ) -> MultiFrameCombState:
        """Apply ``exp(i*pi*power*n_mode^2/8)`` as finite rotation frames."""

        coeffs = kerr_rotation_coefficients(int(power))
        n_modes = len(descriptor.a) // 2
        frames: list[KerrFrame] = []
        for r, coeff in enumerate(coeffs):
            if abs(coeff) <= float(tol):
                continue
            work = copy.deepcopy(descriptor)
            angle = float(r * math.pi / 4.0)
            work.apply_symplectic(rotation(n_modes, int(mode), angle))
            frames.append(KerrFrame(complex(coeff), work, angle))
        if not frames:
            raise ValueError("Kerr expansion produced no nonzero frames.")
        return cls(tuple(frames), label=label or f"kerr-power-{int(power)}")

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def num_modes(self) -> int:
        if not self.frames:
            return 0
        return len(self.frames[0].descriptor.a) // 2

    def apply_kerr(
        self,
        *,
        mode: int = 0,
        power: int = 1,
        tol: float = 1e-12,
        label: str | None = None,
    ) -> MultiFrameCombState:
        """Apply ``U_K**power`` to every branch and expand the frame sum."""

        frames: list[KerrFrame] = []
        for frame in self.frames:
            expanded = MultiFrameCombState.from_kerr(
                frame.descriptor,
                mode=mode,
                power=power,
                tol=tol,
            )
            for child in expanded.frames:
                frames.append(
                    KerrFrame(
                        weight=frame.weight * child.weight,
                        descriptor=child.descriptor,
                        angle=child.angle,
                    )
                )
        if not frames:
            raise ValueError("Kerr expansion produced no nonzero frames.")
        return MultiFrameCombState(tuple(frames), label=label or f"{self.label}-kerr-power-{int(power)}")

    def apply_rotation(
        self,
        angle: float,
        *,
        mode: int = 0,
        label: str | None = None,
    ) -> MultiFrameCombState:
        """Apply a Gaussian phase-space rotation to every frame."""

        frames: list[KerrFrame] = []
        for frame in self.frames:
            work = copy.deepcopy(frame.descriptor)
            work.apply_symplectic(rotation(self.num_modes, int(mode), float(angle)))
            frames.append(KerrFrame(frame.weight, work, frame.angle + float(angle)))
        return MultiFrameCombState(tuple(frames), label=label or f"{self.label}-rotated")

    def apply_weyl(
        self,
        beta_qqpp: Sequence[float],
        *,
        label: str | None = None,
    ) -> MultiFrameCombState:
        """Apply ``exp(i beta.r)`` to every frame as a Gaussian displacement."""

        beta = np.asarray(beta_qqpp, dtype=float)
        if beta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected beta shape {(2 * self.num_modes,)}, got {beta.shape}.")
        frames: list[KerrFrame] = []
        for frame in self.frames:
            work = copy.deepcopy(frame.descriptor)
            work.apply_displacement(weyl_beta_to_displacement(beta, hbar=float(work.hbar)))
            frames.append(KerrFrame(frame.weight, work, frame.angle))
        return MultiFrameCombState(tuple(frames), label=label or f"{self.label}-weyl")

    def apply_weyl_xpxp_hbar2(
        self,
        beta_xpxp_hbar2: Sequence[float],
        *,
        label: str | None = None,
    ) -> MultiFrameCombState:
        """Apply one explicitly historical hbar=2/xpxp Weyl generator."""

        return self.apply_weyl(beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2), label=label)

    def _pair_log_terms(self, other: MultiFrameCombState, beta: np.ndarray | None = None) -> np.ndarray:
        terms = []
        for bra_frame in self.frames:
            bra_log = np.conjugate(_log_weight(bra_frame.weight))
            for ket_frame in other.frames:
                ket_log = _log_weight(ket_frame.weight)
                terms.append(
                    bra_log
                    + ket_log
                    + cross_gaussian_comb_log(bra_frame.descriptor, ket_frame.descriptor, beta)
                )
        return np.asarray(terms, dtype=complex)

    def log_overlap(self, other: MultiFrameCombState | None = None) -> complex:
        rhs = self if other is None else other
        return logsumexp_complex_flat(self._pair_log_terms(rhs, None))

    def log_norm(self) -> complex:
        return self.log_overlap(self)

    def overlap(self, other: MultiFrameCombState, *, normalize: bool = False) -> complex:
        log_value = self.log_overlap(other)
        if normalize:
            log_value -= 0.5 * (self.log_norm() + other.log_norm())
        return complex(np.exp(log_value))

    def characteristic(
        self,
        beta_qqpp: Sequence[float],
        *,
        normalize: bool = True,
        return_stats: bool = False,
    ):
        beta = np.asarray(beta_qqpp, dtype=complex)
        if beta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected beta shape {(2 * self.num_modes,)}, got {beta.shape}.")
        log_value = logsumexp_complex_flat(self._pair_log_terms(self, beta))
        stats = {
            "backend": "qomb-kerr-multiframe",
            "num_frames": int(self.num_frames),
            "branch_pair_terms": int(self.num_frames * self.num_frames),
            "normalized": bool(normalize),
        }
        if normalize:
            log_norm = self.log_norm()
            log_value -= log_norm
            stats["log_norm_re"] = float(log_norm.real)
            stats["log_norm_im"] = float(log_norm.imag)
        out = complex(np.exp(log_value))
        return (out, stats) if return_stats else out

    def characteristic_xpxp_hbar2(
        self,
        beta_xpxp_hbar2: Sequence[float],
        *,
        normalize: bool = True,
        return_stats: bool = False,
    ):
        """Evaluate one explicitly historical hbar=2/xpxp characteristic probe."""

        return self.characteristic(
            beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2),
            normalize=normalize,
            return_stats=return_stats,
        )

    def annihilation_overlap(
        self,
        other: MultiFrameCombState,
        *,
        bra_mode: int | None = None,
        ket_mode: int | None = 0,
        normalize: bool = False,
        method: str = "theta",
        direct_max_pair_terms: int = 250_000,
    ) -> complex:
        """Branch-summed annihilation-prefactor overlap."""

        return self.annihilation_power_overlap(
            other,
            bra_mode=bra_mode,
            ket_mode=ket_mode,
            bra_power=0 if bra_mode is None else 1,
            ket_power=0 if ket_mode is None else 1,
            normalize=normalize,
            method=method,
            direct_max_pair_terms=direct_max_pair_terms,
        )

    def annihilation_power_overlap(
        self,
        other: MultiFrameCombState,
        *,
        bra_mode: int | None = None,
        ket_mode: int | None = 0,
        bra_power: int = 0,
        ket_power: int = 1,
        normalize: bool = False,
        method: str = "theta",
        direct_max_pair_terms: int = 250_000,
    ) -> complex:
        """Branch-summed ``<a^bra_power self|a^ket_power other>`` overlap."""

        method = _validate_annihilation_overlap_method(method)
        total = 0.0 + 0.0j
        for bra_frame in self.frames:
            bra_weight = np.conjugate(bra_frame.weight)
            for ket_frame in other.frames:
                pair_method = _annihilation_pair_method(
                    bra_frame.descriptor,
                    ket_frame.descriptor,
                    method=method,
                    direct_max_pair_terms=direct_max_pair_terms,
                )
                overlap = (
                    direct_cross_annihilation_power_overlap
                    if pair_method == "direct"
                    else cross_annihilation_power_overlap
                )
                total += (
                    bra_weight
                    * ket_frame.weight
                    * overlap(
                        bra_frame.descriptor,
                        ket_frame.descriptor,
                        bra_mode=bra_mode,
                        ket_mode=ket_mode,
                        bra_power=bra_power,
                        ket_power=ket_power,
                    )
                )
        if normalize:
            total /= np.exp(0.5 * (self.log_norm() + other.log_norm()))
        return complex(total)

    def annihilation_power_weyl_overlap(
        self,
        other: MultiFrameCombState,
        beta_qqpp: Sequence[float],
        *,
        bra_mode: int | None = None,
        ket_mode: int | None = 0,
        bra_power: int = 0,
        ket_power: int = 1,
        normalize: bool = False,
        method: str = "theta",
        direct_max_pair_terms: int = 250_000,
    ) -> complex:
        """Branch-summed ``<a^m self|W(beta)|a^n other>`` overlap."""

        beta = np.asarray(beta_qqpp, dtype=complex)
        if beta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected beta shape {(2 * self.num_modes,)}, got {beta.shape}.")
        method = _validate_annihilation_overlap_method(method)
        total = 0.0 + 0.0j
        for bra_frame in self.frames:
            bra_weight = np.conjugate(bra_frame.weight)
            for ket_frame in other.frames:
                pair_method = _annihilation_pair_method(
                    bra_frame.descriptor,
                    ket_frame.descriptor,
                    method=method,
                    direct_max_pair_terms=direct_max_pair_terms,
                )
                overlap = (
                    direct_cross_annihilation_power_weyl_overlap
                    if pair_method == "direct"
                    else cross_annihilation_power_weyl_overlap
                )
                total += (
                    bra_weight
                    * ket_frame.weight
                    * overlap(
                        bra_frame.descriptor,
                        ket_frame.descriptor,
                        beta,
                        bra_mode=bra_mode,
                        ket_mode=ket_mode,
                        bra_power=bra_power,
                        ket_power=ket_power,
                    )
                )
        if normalize:
            total /= np.exp(0.5 * (self.log_norm() + other.log_norm()))
        return complex(total)

    def annihilation_power_weyl_overlap_xpxp_hbar2(
        self,
        other: MultiFrameCombState,
        beta_xpxp_hbar2: Sequence[float],
        **kwargs,
    ) -> complex:
        """Historical hbar=2/xpxp adapter for a Weyl-annihilation overlap."""

        return self.annihilation_power_weyl_overlap(
            other, beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2), **kwargs
        )

    def photon_number(self, *, mode: int = 0, normalize: bool = True) -> complex:
        """Return ``<a_mode^dag a_mode>`` for this multi-frame state."""

        return self.annihilation_overlap(self, bra_mode=int(mode), ket_mode=int(mode), normalize=normalize)


def _as_multiframe_state(state) -> MultiFrameCombState:
    if isinstance(state, MultiFrameCombState):
        return state
    return MultiFrameCombState.single(state)


def _validate_loss_inputs(gamma: float, loss_order: int, normal_order_cutoff: int) -> tuple[float, int, int]:
    gamma = float(gamma)
    loss_order = int(loss_order)
    normal_order_cutoff = int(normal_order_cutoff)
    if gamma < 0.0 or gamma >= 1.0 or not np.isfinite(gamma):
        raise ValueError("gamma must satisfy 0 <= gamma < 1.")
    if loss_order < 0:
        raise ValueError("loss_order must be nonnegative.")
    if normal_order_cutoff < 0:
        raise ValueError("normal_order_cutoff must be nonnegative.")
    return gamma, loss_order, normal_order_cutoff


def _validate_annihilation_overlap_method(method: str) -> str:
    value = str(method)
    if value not in {"theta", "direct", "auto"}:
        raise ValueError("method must be 'theta', 'direct', or 'auto'.")
    return value


def _label_pair_count(descriptor) -> int:
    count = 1
    for kmax in descriptor.kmax:
        count *= 2 * int(kmax) + 1
    return int(count * count)


def _annihilation_pair_method(
    bra,
    ket,
    *,
    method: str,
    direct_max_pair_terms: int,
) -> str:
    method = _validate_annihilation_overlap_method(method)
    if method != "auto":
        return method
    if bra.pins or ket.pins:
        return "theta"
    if tuple(bra.kmax) != tuple(ket.kmax):
        return "theta"
    if not bra.kmax or all(int(kmax) == 0 for kmax in bra.kmax):
        return "theta"
    if _label_pair_count(bra) <= int(direct_max_pair_terms):
        return "direct"
    return "theta"


def amplitude_damping_transition_amplitude(
    bra,
    ket,
    *,
    gamma: float,
    loss_order: int,
    mode: int = 0,
    normal_order_cutoff: int = 12,
    method: str = "auto",
    direct_max_pair_terms: int = 250_000,
) -> complex:
    """Return ``<bra|E_loss_order|ket>`` for the amplitude-damping Kraus map.

    The Kraus operator is

    ``E_l = sqrt(gamma^l/l!) * (sqrt(1-gamma))^n * a^l``.

    The no-jump factor is contracted natively via the normal-ordering identity
    ``s^n = :exp((s - 1) a^dag a):``.
    """

    gamma, ell, cutoff = _validate_loss_inputs(gamma, loss_order, normal_order_cutoff)
    method = _validate_annihilation_overlap_method(method)
    if gamma == 0.0 and ell > 0:
        return 0.0 + 0.0j
    bra_state = _as_multiframe_state(bra)
    ket_state = _as_multiframe_state(ket)
    shrink = math.sqrt(1.0 - gamma)
    prefactor = math.sqrt((gamma ** ell) / math.factorial(ell))
    total = 0.0 + 0.0j
    for k in range(cutoff + 1):
        coeff = ((shrink - 1.0) ** k) / math.factorial(k)
        if coeff == 0.0:
            continue
        total += coeff * bra_state.annihilation_power_overlap(
            ket_state,
            bra_mode=int(mode),
            ket_mode=int(mode),
            bra_power=k,
            ket_power=k + ell,
            method=method,
            direct_max_pair_terms=direct_max_pair_terms,
        )
    return complex(prefactor * total)


def direct_amplitude_damping_transition_amplitude(
    bra,
    ket,
    *,
    gamma: float,
    loss_order: int,
    mode: int = 0,
    normal_order_cutoff: int = 12,
) -> complex:
    """Direct finite-label referee for ``amplitude_damping_transition_amplitude``."""

    gamma, ell, cutoff = _validate_loss_inputs(gamma, loss_order, normal_order_cutoff)
    if gamma == 0.0 and ell > 0:
        return 0.0 + 0.0j
    if isinstance(bra, MultiFrameCombState) or isinstance(ket, MultiFrameCombState):
        raise TypeError("direct amplitude damping referee accepts single descriptors only.")
    shrink = math.sqrt(1.0 - gamma)
    prefactor = math.sqrt((gamma ** ell) / math.factorial(ell))
    total = 0.0 + 0.0j
    for k in range(cutoff + 1):
        coeff = ((shrink - 1.0) ** k) / math.factorial(k)
        if coeff == 0.0:
            continue
        total += coeff * direct_cross_annihilation_power_overlap(
            bra,
            ket,
            bra_mode=int(mode),
            ket_mode=int(mode),
            bra_power=k,
            ket_power=k + ell,
        )
    return complex(prefactor * total)


def amplitude_damping_loss_probability(
    state,
    *,
    gamma: float,
    loss_order: int,
    mode: int = 0,
    normal_order_cutoff: int = 12,
    normalize: bool = True,
    method: str = "auto",
    direct_max_pair_terms: int = 250_000,
) -> complex:
    """Return ``<state|E_l^dag E_l|state>`` for amplitude damping."""

    gamma, ell, cutoff = _validate_loss_inputs(gamma, loss_order, normal_order_cutoff)
    method = _validate_annihilation_overlap_method(method)
    work = _as_multiframe_state(state)
    eta = 1.0 - gamma
    prefactor = (gamma ** ell) / math.factorial(ell)
    total = 0.0 + 0.0j
    for k in range(cutoff + 1):
        coeff = ((eta - 1.0) ** k) / math.factorial(k)
        if coeff == 0.0:
            continue
        total += coeff * work.annihilation_power_overlap(
            work,
            bra_mode=int(mode),
            ket_mode=int(mode),
            bra_power=k + ell,
            ket_power=k + ell,
            method=method,
            direct_max_pair_terms=direct_max_pair_terms,
        )
    value = prefactor * total
    if normalize:
        value /= np.exp(work.log_norm())
    return complex(value)


def amplitude_damping_loss_probabilities(
    state,
    *,
    gamma: float,
    max_loss_order: int,
    mode: int = 0,
    normal_order_cutoff: int = 12,
    normalize: bool = True,
    method: str = "auto",
    direct_max_pair_terms: int = 250_000,
) -> np.ndarray:
    """Return branch probabilities for loss orders ``0..max_loss_order``."""

    max_loss_order = int(max_loss_order)
    if max_loss_order < 0:
        raise ValueError("max_loss_order must be nonnegative.")
    return np.asarray(
        [
            amplitude_damping_loss_probability(
                state,
                gamma=gamma,
                loss_order=ell,
                mode=mode,
                normal_order_cutoff=normal_order_cutoff,
                normalize=normalize,
                method=method,
                direct_max_pair_terms=direct_max_pair_terms,
            )
            for ell in range(max_loss_order + 1)
        ],
        dtype=complex,
    )


def kerr_loss_during_no_jump_transition_amplitude(
    bra,
    ket,
    *,
    gamma: float,
    mode: int = 0,
    kerr_power: int = 1,
    normal_order_cutoff: int = 12,
) -> complex:
    """Return ``<bra|K_0|ket>`` for no-jump evolution during Kerr.

    Since ``n`` commutes with the Kerr Hamiltonian, the no-jump trajectory is
    ``U_K eta^(n/2)``.
    """

    _validate_loss_inputs(gamma, 0, normal_order_cutoff)
    transformed_bra = _as_multiframe_state(bra).apply_kerr(mode=mode, power=-int(kerr_power))
    return amplitude_damping_transition_amplitude(
        transformed_bra,
        ket,
        gamma=gamma,
        loss_order=0,
        mode=mode,
        normal_order_cutoff=normal_order_cutoff,
    )


def kerr_loss_during_single_jump_transition_amplitude(
    bra,
    ket,
    *,
    gamma: float,
    jump_time: float,
    mode: int = 0,
    kerr_power: int = 1,
    normal_order_cutoff: int = 12,
) -> complex:
    """Return ``<bra|K_1(t)|ket>`` for one photon loss during Kerr.

    ``jump_time`` is the fractional time in ``[0, 1]``.  With
    ``eta=1-gamma`` and ``lambda=-log(eta)``, the one-jump trajectory factors as

    ``sqrt(lambda) eta^(t/2) exp(i*pi*kerr_power*t/8)
       U_K^power exp(i*pi*kerr_power*t*n/4) eta^(n/2) a``.
    """

    return kerr_loss_during_ordered_jumps_transition_amplitude(
        bra,
        ket,
        gamma=gamma,
        jump_times=(float(jump_time),),
        mode=mode,
        kerr_power=kerr_power,
        normal_order_cutoff=normal_order_cutoff,
    )


def kerr_loss_during_ordered_jumps_transition_amplitude(
    bra,
    ket,
    *,
    gamma: float,
    jump_times: Sequence[float],
    mode: int = 0,
    kerr_power: int = 1,
    normal_order_cutoff: int = 12,
) -> complex:
    """Return ``<bra|K_m(t_1,...,t_m)|ket>`` for ordered Kerr-loss jumps."""

    times = tuple(float(t) for t in jump_times)
    gamma, loss_order, cutoff = _validate_loss_inputs(gamma, len(times), normal_order_cutoff)
    if loss_order == 0:
        return kerr_loss_during_no_jump_transition_amplitude(
            bra,
            ket,
            gamma=gamma,
            mode=mode,
            kerr_power=kerr_power,
            normal_order_cutoff=cutoff,
        )
    if gamma == 0.0:
        return 0.0 + 0.0j
    if any((not np.isfinite(t)) or t < 0.0 or t > 1.0 for t in times):
        raise ValueError("jump_times must lie in [0, 1].")
    if any(times[idx] > times[idx + 1] for idx in range(len(times) - 1)):
        raise ValueError("jump_times must be sorted in nondecreasing order.")

    eta = 1.0 - gamma
    rate = -math.log1p(-gamma)
    power = int(kerr_power)
    alpha = power * math.pi / 8.0
    time_sum = float(sum(times))
    boundaries = (0.0, *times, 1.0)
    j2_average = 0.0
    for jumps_so_far in range(loss_order + 1):
        interval = boundaries[jumps_so_far + 1] - boundaries[jumps_so_far]
        j2_average += float(jumps_so_far * jumps_so_far) * interval
    rotation_angle = 2.0 * alpha * time_sum
    phase_constant = alpha * (j2_average - loss_order * loss_order + 2.0 * loss_order * time_sum)
    transformed_bra = (
        _as_multiframe_state(bra)
        .apply_kerr(mode=mode, power=-power)
        .apply_rotation(-rotation_angle, mode=mode)
    )
    base = amplitude_damping_transition_amplitude(
        transformed_bra,
        ket,
        gamma=gamma,
        loss_order=loss_order,
        mode=mode,
        normal_order_cutoff=cutoff,
    )
    scale = (
        math.sqrt(math.factorial(loss_order))
        * ((rate / gamma) ** (0.5 * loss_order))
        * (eta ** (0.5 * time_sum))
        * np.exp(1.0j * phase_constant)
    )
    return complex(scale * base)


__all__ = [
    "KerrFrame",
    "MultiFrameCombState",
    "amplitude_damping_loss_probabilities",
    "amplitude_damping_loss_probability",
    "amplitude_damping_transition_amplitude",
    "beta_xpxp_hbar2_to_qqpp",
    "cross_annihilation_overlap",
    "cross_annihilation_power_overlap",
    "cross_annihilation_power_weyl_overlap",
    "cross_annihilation_power_weyl_overlap_xpxp_hbar2",
    "cross_gaussian_comb_log",
    "cross_gaussian_comb_log_xpxp_hbar2",
    "direct_amplitude_damping_transition_amplitude",
    "direct_cross_annihilation_overlap",
    "direct_cross_annihilation_power_overlap",
    "direct_cross_annihilation_power_weyl_overlap",
    "direct_cross_annihilation_power_weyl_overlap_xpxp_hbar2",
    "direct_cross_gaussian_comb_log",
    "direct_cross_gaussian_comb_log_xpxp_hbar2",
    "kerr_loss_during_no_jump_transition_amplitude",
    "kerr_loss_during_ordered_jumps_transition_amplitude",
    "kerr_loss_during_single_jump_transition_amplitude",
    "kerr_frame_rank",
    "kerr_rotation_coefficients",
    "photon_number_expectation",
    "reconstruct_kerr_phase",
    "weyl_beta_to_displacement",
    "weyl_beta_xpxp_hbar2_to_displacement_qqpp",
]
