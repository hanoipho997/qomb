"""Native finite GKPTheta query backends.

This module is intentionally independent of LCG.  It uses the doubled theta
quadratic induced by a pure comb descriptor and contracts the finite factor
graph directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .conventions import HBAR
from .gates import j_matrix
from .planner import ThetaPlanner


def logsumexp_complex_flat(values: np.ndarray) -> complex:
    values = np.asarray(values, dtype=complex)
    if values.size == 0:
        return -np.inf + 0.0j
    shift = float(np.max(values.real))
    total = np.sum(np.exp(values - shift))
    if total == 0:
        return -np.inf + 0.0j
    return shift + np.log(abs(total)) + 1j * np.angle(total)


def doubled_factor_values(kmax: int) -> np.ndarray:
    ks = np.arange(-int(kmax), int(kmax) + 1)
    return np.array([(k, kb) for k in ks for kb in ks], dtype=float)


@dataclass(frozen=True)
class DoubledThetaParameters:
    """Doubled finite theta quadratic for a pure comb descriptor."""

    offset: np.ndarray
    matrix: np.ndarray
    cov: np.ndarray
    log_const: complex
    log_linear: np.ndarray
    log_quad: np.ndarray
    factors: tuple[np.ndarray, ...]
    hbar: float

    @property
    def num_vars(self) -> int:
        return int(self.log_linear.shape[0])

    @property
    def implicit_terms(self) -> int:
        total = 1
        for factor in self.factors:
            total *= len(factor)
        return int(total)


def doubled_theta_parameters(state) -> DoubledThetaParameters:
    """Build native doubled-theta parameters from a canonical descriptor."""

    if not np.isclose(float(state.hbar), HBAR, atol=1e-14, rtol=0.0):
        raise ValueError(
            "native theta contraction requires canonical hbar=1 qqpp descriptor data; "
            "convert legacy data through PureCombState.from_xpxp_hbar2 first."
        )

    n = len(state.a) // 2
    s = state.Xi.shape[1]
    j = j_matrix(n)
    gram = state.Xi.T @ j.T @ state.V @ j @ state.Xi
    gj = state.Xi.T @ j @ state.Xi

    matrix = np.zeros((2 * n, 2 * s), dtype=complex)
    ket_columns = 0.5 * state.Xi + 1.0j / state.hbar * (state.V @ j @ state.Xi)
    for idx in range(s):
        matrix[:, 2 * idx] = ket_columns[:, idx]
        matrix[:, 2 * idx + 1] = np.conjugate(ket_columns[:, idx])

    log_linear = np.zeros(2 * s, dtype=complex)
    ket_linear = state.ell + 0.5j / state.hbar * (state.Xi.T @ j.T @ state.a)
    for idx in range(s):
        log_linear[2 * idx] = ket_linear[idx]
        log_linear[2 * idx + 1] = np.conjugate(ket_linear[idx])

    qkk = state.Q - gram / (2.0 * state.hbar**2)
    qbb = np.conjugate(state.Q) - gram / (2.0 * state.hbar**2)
    qkb = gram / (2.0 * state.hbar**2) - 0.25j / state.hbar * gj
    log_quad = np.zeros((2 * s, 2 * s), dtype=complex)
    for i in range(s):
        for jdx in range(s):
            log_quad[2 * i, 2 * jdx] = qkk[i, jdx]
            log_quad[2 * i + 1, 2 * jdx + 1] = qbb[i, jdx]
            log_quad[2 * i, 2 * jdx + 1] = qkb[i, jdx]
            log_quad[2 * jdx + 1, 2 * i] = qkb[i, jdx]
    log_quad = 0.5 * (log_quad + log_quad.T)

    return DoubledThetaParameters(
        offset=np.asarray(state.a, dtype=complex),
        matrix=matrix,
        cov=np.asarray(state.V, dtype=complex),
        log_const=complex(2.0 * np.real(state.c)),
        log_linear=log_linear,
        log_quad=log_quad,
        factors=tuple(doubled_factor_values(kmax) for kmax in state.kmax),
        hbar=float(state.hbar),
    )


def pin_conditioned_doubled_theta_parameters(
    state,
) -> tuple[DoubledThetaParameters, tuple[int, ...]]:
    """Apply every stored q-homodyne pin to the doubled theta descriptor.

    ``PureCombState`` retains measured modes as scalar q pins. Native queries,
    however, need the conditional dyad on the unmeasured modes. For each pin
    this function multiplies every doubled-lattice term by the exact Gaussian
    q density and applies the corresponding Schur update to its remaining
    Gaussian mean and covariance.

    The returned mode tuple contains the surviving *original* mode labels.
    Its parameter arrays are in canonical grouped ``qqpp`` order for those
    modes. This function performs no finite-window normalization, clipping, or
    real coercion and is the stable package boundary for downstream physical
    factor builders.
    """

    params = doubled_theta_parameters(state)
    active_modes = list(range(len(state.a) // 2))
    if not state.pins:
        return params, tuple(active_modes)

    offset = np.array(params.offset, dtype=complex, copy=True)
    matrix = np.array(params.matrix, dtype=complex, copy=True)
    covariance = np.array(params.cov, dtype=complex, copy=True)
    log_const = complex(params.log_const)
    log_linear = np.array(params.log_linear, dtype=complex, copy=True)
    log_quad = np.array(params.log_quad, dtype=complex, copy=True)

    # Schur conditioning is order-independent mathematically. Sorting by the
    # persistent/original mode label makes the numerical path deterministic
    # even when otherwise equivalent pin dictionaries were built differently.
    for original_mode, value in sorted(state.pins.items()):
        original_mode = int(original_mode)
        if original_mode not in active_modes:
            raise ValueError(f"mode {original_mode} is pinned more than once or unavailable.")
        current_mode = active_modes.index(original_mode)
        current_modes = len(active_modes)
        q_idx = current_mode
        p_idx = current_modes + current_mode
        keep = np.array(
            [idx for idx in range(2 * current_modes) if idx not in {q_idx, p_idx}],
            dtype=int,
        )

        sigma_complex = complex(covariance[q_idx, q_idx])
        if abs(sigma_complex.imag) > 1.0e-10 or sigma_complex.real <= 0.0:
            raise ValueError(f"pinned q variance must be positive real, got {sigma_complex!r}.")
        sigma = float(sigma_complex.real)
        cross_covariance = covariance[keep, q_idx]
        gain = cross_covariance / sigma
        mean_const = complex(offset[q_idx])
        mean_linear = matrix[q_idx].copy()
        residual = complex(float(value)) - mean_const

        log_const = (
            log_const
            - 0.5 * residual * residual / sigma
            - 0.5 * np.log(2.0 * np.pi * sigma)
        )
        log_linear = log_linear + (residual / sigma) * mean_linear
        log_quad = log_quad - 0.5 * np.outer(mean_linear, mean_linear) / sigma
        offset = offset[keep] + gain * residual
        matrix = matrix[keep] - gain[:, np.newaxis] * mean_linear[np.newaxis, :]
        covariance = covariance[np.ix_(keep, keep)] - np.outer(
            cross_covariance,
            covariance[q_idx, keep],
        ) / sigma
        # Preserve exact symmetry up to the roundoff introduced by sequential
        # Schur complements; this is not a positivity repair or projection.
        covariance = 0.5 * (covariance + covariance.T)
        log_quad = 0.5 * (log_quad + log_quad.T)
        active_modes.pop(current_mode)

    return (
        DoubledThetaParameters(
            offset=offset,
            matrix=matrix,
            cov=covariance,
            log_const=log_const,
            log_linear=log_linear,
            log_quad=log_quad,
            factors=params.factors,
            hbar=params.hbar,
        ),
        tuple(active_modes),
    )


def _project_query_after_pins(
    state,
    vector_qqpp: np.ndarray,
    active_modes: tuple[int, ...],
    *,
    name: str,
) -> tuple[np.ndarray, complex]:
    """Project a full canonical query to free modes and return its pin offset."""

    vector = np.asarray(vector_qqpp, dtype=complex)
    num_modes = len(state.a) // 2
    if vector.shape != (2 * num_modes,):
        raise ValueError(f"expected {name} shape {(2 * num_modes,)}, got {vector.shape}.")

    pinned_modes = tuple(sorted(int(mode) for mode in state.pins))
    if pinned_modes:
        pinned_momentum = vector[num_modes + np.asarray(pinned_modes, dtype=int)]
        if np.any(pinned_momentum != 0.0):
            raise ValueError(f"{name} momentum components on pinned modes are not supported.")
    q_part = vector[:num_modes]
    p_part = vector[num_modes:]
    active = np.asarray(active_modes, dtype=int)
    projected = np.concatenate((q_part[active], p_part[active]))
    pinned_offset = sum(
        (q_part[int(mode)] * float(value) for mode, value in state.pins.items()),
        start=0.0 + 0.0j,
    )
    return projected, complex(pinned_offset)


def _factor_slices(factors: tuple[np.ndarray, ...]) -> list[slice]:
    out: list[slice] = []
    pos = 0
    for factor in factors:
        stop = pos + factor.shape[1]
        out.append(slice(pos, stop))
        pos = stop
    return out


def theta_planner_from_quadratic(
    params: DoubledThetaParameters,
    const: complex,
    linear: np.ndarray,
    quad: np.ndarray,
    *,
    edge_tol: float = 1e-14,
) -> ThetaPlanner:
    """Create a native finite factor graph for a doubled theta quadratic."""

    linear = np.asarray(linear, dtype=complex)
    quad = np.asarray(quad, dtype=complex)
    slices = _factor_slices(params.factors)
    unary_logs = []
    for factor, sl in zip(params.factors, slices):
        linear_block = linear[sl]
        quad_block = quad[sl, sl]
        unary_logs.append(factor @ linear_block + np.einsum("mi,ij,mj->m", factor, quad_block, factor))

    pair_logs: dict[tuple[int, int], np.ndarray] = {}
    for i in range(len(params.factors)):
        for j in range(i + 1, len(params.factors)):
            block = quad[slices[i], slices[j]] + quad[slices[j], slices[i]].T
            log_matrix = np.einsum("mi,ij,nj->mn", params.factors[i], block, params.factors[j])
            if log_matrix.size and float(np.max(np.abs(log_matrix))) > float(edge_tol):
                pair_logs[(i, j)] = np.asarray(log_matrix, dtype=complex)
    return ThetaPlanner(complex(const), unary_logs, pair_logs)


def theta_partition_log_params(
    params: DoubledThetaParameters,
    const: complex,
    linear: np.ndarray,
    quad: np.ndarray,
    *,
    return_stats: bool = False,
) -> complex | tuple[complex, dict]:
    """Contract ``sum_z exp(const + linear.z + z.quad.z)`` natively."""

    if not params.factors:
        stats = {
            "backend": "qomb-native-empty",
            "contraction": "theta",
            "implicit_terms": 1,
            "factor_terms": [],
            "theta_setup_time_s": 0.0,
            "theta_time_s": 0.0,
        }
        value = complex(const)
        return (value, stats) if return_stats else value

    t_setup = time.perf_counter()
    planner = theta_planner_from_quadratic(params, const, linear, quad)
    setup_time = time.perf_counter() - t_setup
    t0 = time.perf_counter()
    value, stats = planner.contract_logZ()
    stats.update(
        {
            "backend": "qomb-native-theta",
            "contraction": "theta",
            "implicit_terms": int(params.implicit_terms),
            "factor_terms": [int(len(factor)) for factor in params.factors],
            "theta_setup_time_s": float(setup_time),
            "theta_time_s": float(time.perf_counter() - t0),
        }
    )
    return (value, stats) if return_stats else value


def theta_partition_log(state, *, return_stats: bool = False):
    """Native doubled norm contraction, including stored q-homodyne pins."""

    params, active_modes = pin_conditioned_doubled_theta_parameters(state)
    value, stats = theta_partition_log_params(
        params,
        params.log_const,
        params.log_linear,
        params.log_quad,
        return_stats=True,
    )
    stats.update(
        {
            "pin_conditioning": "exact-gaussian-schur",
            "num_conditioned_q_pins": int(len(state.pins)),
            "active_original_modes": [int(mode) for mode in active_modes],
        }
    )
    return (value, stats) if return_stats else value


def direct_partition_log(state) -> complex:
    """Direct finite doubled enumeration, used as a small-state referee."""

    params = doubled_theta_parameters(state)
    if not params.factors:
        return complex(params.log_const)
    grids = np.meshgrid(*[np.arange(len(values)) for values in params.factors], indexing="ij")
    choices = np.stack([grid.ravel() for grid in grids], axis=1)
    indices = np.empty((len(choices), params.num_vars), dtype=float)
    for row_idx, row in enumerate(choices):
        indices[row_idx] = np.concatenate([params.factors[f][row[f]] for f in range(len(params.factors))])
    logw = params.log_const + indices @ params.log_linear + np.einsum("ti,ij,tj->t", indices, params.log_quad, indices)
    return logsumexp_complex_flat(logw)


def characteristic_theta(state, beta_qqpp: np.ndarray, *, normalize: bool = True, return_stats: bool = False):
    """Raw complex characteristic at a canonical qqpp generator.

    Pinned q coordinates contribute their exact classical phase. Momentum
    queries on a measured mode are refused because that mode is absent from the
    postselected output state.
    """

    beta = np.asarray(beta_qqpp, dtype=complex)
    params, active_modes = pin_conditioned_doubled_theta_parameters(state)
    projected_beta, pinned_offset = _project_query_after_pins(
        state,
        beta,
        active_modes,
        name="beta",
    )
    mu0 = params.offset @ projected_beta
    mu_linear = params.matrix.T @ projected_beta
    const = (
        params.log_const
        - 0.5 * (projected_beta @ params.cov @ projected_beta)
        + 1.0j * (mu0 + pinned_offset)
    )
    linear = params.log_linear + 1.0j * mu_linear
    log_value, stats = theta_partition_log_params(
        params,
        const,
        linear,
        params.log_quad,
        return_stats=True,
    )
    if normalize:
        log_norm, norm_stats = theta_partition_log_params(
            params,
            params.log_const,
            params.log_linear,
            params.log_quad,
            return_stats=True,
        )
        log_value -= log_norm
        stats.update({f"norm_{key}": value for key, value in norm_stats.items()})
    stats.update(
        {
            "pin_conditioning": "exact-gaussian-schur",
            "num_conditioned_q_pins": int(len(state.pins)),
            "active_original_modes": [int(mode) for mode in active_modes],
            "raw_complex": True,
            "normalized_by_state_norm": bool(normalize),
            "presentation_transform": "none",
        }
    )
    out = complex(np.exp(log_value))
    return (out, stats) if return_stats else out


def _trapezoid(values: np.ndarray, axis: np.ndarray) -> complex:
    trap = getattr(np, "trapezoid", None) or np.trapz
    return complex(trap(values, axis))


def raw_linear_marginal_theta(
    state,
    coeffs_qqpp: np.ndarray,
    axis: np.ndarray,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Return the untouched complex density of a linear quadrature.

    The exact finite-box state norm, not a finite plotting window, fixes the
    scale. Returned samples are never real-coerced, sanitized, clipped, or
    normalized over ``axis``. Window/trapezoid diagnostics are descriptive
    only and explicitly do not certify normalization without quadrature and
    omitted-tail error bounds.
    """

    coeffs = np.asarray(coeffs_qqpp, dtype=complex)
    axis = np.asarray(axis, dtype=float)
    if axis.ndim != 1 or axis.size == 0 or not np.all(np.isfinite(axis)):
        raise ValueError("axis must be a nonempty one-dimensional array of finite values.")
    params, active_modes = pin_conditioned_doubled_theta_parameters(state)
    projected_coeffs, pinned_offset = _project_query_after_pins(
        state,
        coeffs,
        active_modes,
        name="coeffs",
    )
    if projected_coeffs.size == 0 or float(np.max(np.abs(projected_coeffs))) <= 1.0e-14:
        raise ValueError("linear marginal is deterministic after pins; a delta distribution is not grid-sampled.")

    mu0 = params.offset @ projected_coeffs + pinned_offset
    mu_linear = params.matrix.T @ projected_coeffs
    sigma_complex = complex(projected_coeffs @ params.cov @ projected_coeffs)
    if abs(sigma_complex.imag) > 1.0e-10 or sigma_complex.real <= 1.0e-14:
        raise ValueError(f"projected variance must be positive real, got {sigma_complex!r}.")
    sigma = float(sigma_complex.real)
    quad = params.log_quad - 0.5 * np.outer(mu_linear, mu_linear) / sigma
    base_const = params.log_const - 0.5 * np.log(2.0 * np.pi * sigma)

    log_norm, norm_stats = theta_partition_log_params(
        params,
        params.log_const,
        params.log_linear,
        params.log_quad,
        return_stats=True,
    )
    setup = theta_planner_from_quadratic(
        params,
        0.0 + 0.0j,
        np.zeros_like(params.log_linear),
        quad,
    )
    order, order_stats = setup.elimination_order()
    pair_logs = dict(setup.pair_logs)
    stats = {**setup.base_stats(), **order_stats}
    t0 = time.perf_counter()
    logs = []
    max_intermediate = 1
    slices = _factor_slices(params.factors)
    for x in axis:
        delta = complex(x) - mu0
        const_x = base_const - 0.5 * delta * delta / sigma
        linear_x = params.log_linear + delta * mu_linear / sigma
        unary = []
        for factor, sl in zip(params.factors, slices):
            linear_block = linear_x[sl]
            quad_block = quad[sl, sl]
            unary.append(factor @ linear_block + np.einsum("mi,ij,mj->m", factor, quad_block, factor))
        planner = ThetaPlanner(complex(const_x), unary, pair_logs)
        log_value, point_stats = planner.contract_logZ(order, order_stats=order_stats)
        logs.append(log_value)
        max_intermediate = max(max_intermediate, int(point_stats.get("theta_max_intermediate", 1)))
    logs_arr = np.asarray(logs, dtype=complex)
    density = np.asarray(np.exp(logs_arr - complex(log_norm)), dtype=complex)
    if axis.size >= 2:
        window_integral = _trapezoid(density, axis)
        signed_real_area = float(np.real(window_integral))
        positive_area = float(np.real(_trapezoid(np.maximum(density.real, 0.0), axis)))
        negative_area = float(np.real(_trapezoid(np.maximum(-density.real, 0.0), axis)))
    else:
        window_integral = 0.0 + 0.0j
        signed_real_area = 0.0
        positive_area = 0.0
        negative_area = 0.0
    max_abs = float(np.max(np.abs(density)))
    max_abs_imag = float(np.max(np.abs(density.imag)))
    stats.update(
        {
            "backend": "qomb-native-theta",
            "contraction": "theta",
            "implicit_terms": int(params.implicit_terms),
            "factor_terms": [int(len(factor)) for factor in params.factors],
            "axis_points": int(len(axis)),
            "theta_max_intermediate": int(max_intermediate),
            "theta_time_s": float(time.perf_counter() - t0),
            "projected_variance": sigma,
            "pin_conditioning": "exact-gaussian-schur",
            "num_conditioned_q_pins": int(len(state.pins)),
            "active_original_modes": [int(mode) for mode in active_modes],
            "pinned_observable_offset_real": float(np.real(pinned_offset)),
            "pinned_observable_offset_imag": float(np.imag(pinned_offset)),
            "state_log_norm_real": float(np.real(log_norm)),
            "state_log_norm_imag": float(np.imag(log_norm)),
            "norm_theta_max_intermediate": int(norm_stats.get("theta_max_intermediate", 1)),
            "raw_complex": True,
            "presentation_transform": "none",
            "window_trapezoid_integral_real": float(np.real(window_integral)),
            "window_trapezoid_integral_imag": float(np.imag(window_integral)),
            "window_signed_real_area": signed_real_area,
            "window_positive_real_area": positive_area,
            "window_negative_real_area": negative_area,
            "max_abs_imaginary": max_abs_imag,
            "max_relative_imaginary": max_abs_imag / max(max_abs, np.finfo(float).tiny),
            "boundary_max_abs": float(max(abs(density[0]), abs(density[-1]))),
            "quadrature_error_bound": None,
            "omitted_tail_error_bound": None,
            "window_normalization_certified": False,
            "normalization_noncertification_reason": (
                "finite-window trapezoid mass has no independent quadrature or omitted-tail bound"
            ),
        }
    )
    return (density, stats) if return_stats else density


def present_linear_marginal(
    raw_density: np.ndarray,
    axis: np.ndarray,
    *,
    sanitize_nonfinite: bool,
    clip_negative: bool,
    normalize_window: bool,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Explicitly transform raw complex samples for presentation or sampling.

    This helper is intentionally separate from :func:`raw_linear_marginal_theta`.
    Its finite-window normalization is a plotting convention, not a physical
    normalization certificate.
    """

    raw = np.asarray(raw_density, dtype=complex)
    axis_arr = np.asarray(axis, dtype=float)
    if raw.shape != axis_arr.shape or raw.ndim != 1:
        raise ValueError(f"raw_density and axis must have the same 1D shape, got {raw.shape} and {axis_arr.shape}.")
    presented = raw.real.copy()
    if sanitize_nonfinite:
        presented = np.nan_to_num(presented, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_negative:
        presented = np.clip(presented, 0.0, None)
    area_before = float(np.real(_trapezoid(presented, axis_arr))) if axis_arr.size >= 2 else 0.0
    if normalize_window and area_before > 0.0:
        presented = presented / area_before
    stats = {
        "presentation_transform": {
            "real_coercion": True,
            "sanitize_nonfinite": bool(sanitize_nonfinite),
            "clip_negative": bool(clip_negative),
            "normalize_window": bool(normalize_window),
        },
        "discarded_max_abs_imaginary": float(np.max(np.abs(raw.imag))) if raw.size else 0.0,
        "presentation_window_area_before_normalization": area_before,
        "raw_positive_area": area_before,
        "window_normalization_certified": False,
        "normalization_noncertification_reason": (
            "presentation-only finite-window normalization has no independent quadrature or omitted-tail bound"
        ),
    }
    return (presented, stats) if return_stats else presented


def linear_marginal_theta(
    state,
    coeffs_qqpp: np.ndarray,
    axis: np.ndarray,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Legacy presentation density built explicitly from the raw complex API."""

    raw, raw_stats = raw_linear_marginal_theta(
        state,
        coeffs_qqpp,
        axis,
        return_stats=True,
    )
    density, presentation_stats = present_linear_marginal(
        raw,
        axis,
        sanitize_nonfinite=True,
        clip_negative=True,
        normalize_window=True,
        return_stats=True,
    )
    stats = dict(raw_stats)
    stats.update(presentation_stats)
    return (density, stats) if return_stats else density
