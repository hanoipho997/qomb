"""Exact cross-theta quadrature marginals for pure-comb descriptors."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from ...conventions import q_index
from ...native import doubled_theta_parameters, theta_planner_from_quadratic
from ...planner import ThetaPlanner


def _factor_slices(factors: Sequence[np.ndarray]) -> tuple[slice, ...]:
    slices: list[slice] = []
    start = 0
    for factor in factors:
        stop = start + int(np.asarray(factor).shape[1])
        slices.append(slice(start, stop))
        start = stop
    return tuple(slices)


def cross_gaussian_comb_q_marginal_log(
    bra,
    ket,
    mode: int,
    points: Sequence[float],
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Return ``log <bra|delta(points-q_mode)|ket>`` by theta contraction.

    The helper deliberately imports the existing cross-pair primitives lazily
    so the hybrid query layer can reuse them without editing or refactoring the
    dirty Kerr-frame module.
    """

    from ...kerr_frames import (
        _cross_pair_log,
        _cross_pair_mean_cov,
        _validate_cross_inputs,
    )
    from ...polynomial_phase import _quadratic_from_callable

    axis = np.asarray(points, dtype=float)
    if axis.ndim != 1 or not np.all(np.isfinite(axis)):
        raise ValueError("marginal points must be a finite one-dimensional array.")
    num_modes = len(ket.a) // 2
    measured_mode = int(mode)
    if not 0 <= measured_mode < num_modes:
        raise ValueError(f"mode must lie in 0..{num_modes - 1}.")

    beta = np.zeros_like(np.asarray(ket.a, dtype=float), dtype=complex)
    _validate_cross_inputs(bra, ket, beta)
    params = doubled_theta_parameters(ket)
    const, linear, quad = _quadratic_from_callable(
        params.num_vars,
        lambda labels: _cross_pair_log(bra, ket, labels, beta),
    )

    zero = np.zeros(params.num_vars, dtype=float)
    mean_zero, covariance = _cross_pair_mean_cov(bra, ket, zero, beta)
    measured_q = q_index(measured_mode, num_modes)
    mean_offset = complex(mean_zero[measured_q])
    variance = complex(covariance[measured_q, measured_q])
    if abs(variance) < 1e-14:
        raise ValueError("projected cross-marginal variance is numerically zero.")

    mean_linear = np.zeros(params.num_vars, dtype=complex)
    basis = np.eye(params.num_vars, dtype=float)
    for index in range(params.num_vars):
        mean_plus, _ = _cross_pair_mean_cov(bra, ket, basis[index], beta)
        mean_minus, _ = _cross_pair_mean_cov(bra, ket, -basis[index], beta)
        mean_linear[index] = 0.5 * (
            mean_plus[measured_q] - mean_minus[measured_q]
        )

    marginal_quad = quad - 0.5 * np.outer(mean_linear, mean_linear) / variance
    base_const = const - 0.5 * np.log(2.0 * np.pi * variance)
    setup = theta_planner_from_quadratic(
        params,
        0.0 + 0.0j,
        np.zeros_like(linear),
        marginal_quad,
    )
    order, order_stats = setup.elimination_order()
    pair_logs = dict(setup.pair_logs)
    slices = _factor_slices(params.factors)

    started = time.perf_counter()
    logs: list[complex] = []
    max_intermediate = 1
    for point in axis:
        delta = complex(point) - mean_offset
        point_const = base_const - 0.5 * delta * delta / variance
        point_linear = linear + delta * mean_linear / variance
        unary_logs = []
        for factor, factor_slice in zip(params.factors, slices):
            linear_block = point_linear[factor_slice]
            quad_block = marginal_quad[factor_slice, factor_slice]
            unary_logs.append(
                factor @ linear_block
                + np.einsum("mi,ij,mj->m", factor, quad_block, factor)
            )
        planner = ThetaPlanner(complex(point_const), unary_logs, pair_logs)
        log_value, point_stats = planner.contract_logZ(order, order_stats=order_stats)
        logs.append(complex(log_value))
        max_intermediate = max(
            max_intermediate,
            int(point_stats.get("theta_max_intermediate", 1)),
        )

    out = np.asarray(logs, dtype=complex)
    stats = {
        **setup.base_stats(),
        **order_stats,
        "backend": "qomb-native-cross-marginal",
        "contraction": "theta",
        "mode": measured_mode,
        "axis_points": int(axis.size),
        "implicit_terms": int(params.implicit_terms),
        "theta_max_intermediate": int(max_intermediate),
        "theta_time_s": float(time.perf_counter() - started),
    }
    return (out, stats) if return_stats else out


__all__ = ["cross_gaussian_comb_q_marginal_log"]
