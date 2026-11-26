from __future__ import annotations

import numpy as np

from qomb.hybrid import mode
from qomb.hybrid.states import (
    SparseThetaKet,
    ThetaComponent,
    ThetaSuperposition,
    cross_gaussian_comb_q_marginal_log,
)
from qomb.native import logsumexp_complex_flat
from qomb.state import GKPThetaState


def _direct_cross_marginal_log(bra, ket, mode_index: int, points: np.ndarray) -> np.ndarray:
    from qomb.kerr_frames import _cross_pair_log, _cross_pair_mean_cov

    beta = np.zeros_like(ket.a, dtype=complex)
    labels = ket._k_grid()
    out: list[complex] = []
    for point in points:
        terms: list[complex] = []
        for ket_label in labels:
            for bra_label in labels:
                doubled = np.empty(2 * labels.shape[1], dtype=float)
                doubled[0::2] = ket_label
                doubled[1::2] = bra_label
                mean, covariance = _cross_pair_mean_cov(bra, ket, doubled, beta)
                variance = covariance[mode_index, mode_index]
                terms.append(
                    _cross_pair_log(bra, ket, doubled, beta)
                    - 0.5 * np.log(2.0 * np.pi * variance)
                    - 0.5 * (point - mean[mode_index]) ** 2 / variance
                )
        out.append(logsumexp_complex_flat(np.asarray(terms, dtype=complex)))
    return np.asarray(out, dtype=complex)


def test_single_gaussian_physical_marginal_and_rotated_angle_are_analytic() -> None:
    oscillator = mode("osc")
    variance_q = 0.42
    displacement = np.array([0.31, -0.2])
    theta = 0.37
    base = GKPThetaState.squeezed_vacuum(1, vq=variance_q).displace(displacement)
    state = SparseThetaKet(
        0,
        (oscillator,),
        {0: ThetaSuperposition((ThetaComponent(1.0, base),))},
    )
    axis = np.linspace(-8.0, 8.0, 801)

    q_density, q_stats = state.quadrature_marginal(0, axis, return_stats=True)
    q_expected = np.exp(-0.5 * (axis - displacement[0]) ** 2 / variance_q) / np.sqrt(
        2.0 * np.pi * variance_q
    )
    rotated_density, rotated_stats = state.quadrature_marginal(
        0,
        axis,
        angle=theta,
        return_stats=True,
    )
    rotated_mean = displacement[0] * np.cos(theta) + displacement[1] * np.sin(theta)
    # Minimum uncertainty at hbar=1 is Var_q Var_p = 1/4, so Var_p = 1/(4 vq).
    rotated_variance = (
        variance_q * np.cos(theta) ** 2 + np.sin(theta) ** 2 / (4.0 * variance_q)
    )
    rotated_expected = np.exp(
        -0.5 * (axis - rotated_mean) ** 2 / rotated_variance
    ) / np.sqrt(2.0 * np.pi * rotated_variance)

    assert np.max(np.abs(q_density - q_expected)) < 2e-15
    assert np.max(np.abs(rotated_density - rotated_expected)) < 2e-15
    assert abs(q_stats["covered_mass"] - 1.0) < 2e-13
    assert abs(rotated_stats["covered_mass"] - 1.0) < 2e-13


def test_cross_theta_marginal_matches_direct_finite_labels_and_cross_overlap() -> None:
    from qomb.kerr_frames import cross_gaussian_comb_log

    bra = GKPThetaState.qunaught(beta=0.7, kmax=1).displace((-0.15, 0.08)).descriptor
    ket = GKPThetaState.qunaught(beta=0.7, kmax=1).displace((0.2, -0.1)).descriptor
    points = np.linspace(-2.0, 2.0, 9)
    theta_logs = cross_gaussian_comb_q_marginal_log(bra, ket, 0, points)
    direct_logs = _direct_cross_marginal_log(bra, ket, 0, points)
    assert np.max(np.abs(np.exp(theta_logs) - np.exp(direct_logs))) < 3e-15

    wide_axis = np.linspace(-15.0, 15.0, 2001)
    density = np.exp(cross_gaussian_comb_q_marginal_log(bra, ket, 0, wide_axis))
    integral = np.trapezoid(density, wide_axis)
    overlap = np.exp(cross_gaussian_comb_log(bra, ket))
    assert abs(integral - overlap) < 3e-14


def test_homodyne_density_is_not_renormalized_on_a_narrow_grid() -> None:
    oscillator = mode("osc")
    state = SparseThetaKet.vacuum(0, (oscillator,))
    narrow = np.linspace(-0.25, 0.25, 41)
    density, stats = state.quadrature_marginal(0, narrow, return_stats=True)
    # Vacuum has Var(q)=hbar/2=1/2 at hbar=1, so the density is exp(-q^2)/sqrt(pi).
    expected = np.exp(-(narrow**2)) / np.sqrt(np.pi)

    assert np.max(np.abs(density - expected)) < 2e-15
    # The grid covers erf(0.25)=0.2763 of the mass and the peak is 1/sqrt(pi)=0.5642.
    # Renormalizing over this window would report 1.0 and 2.04 instead, so these
    # bounds still fail loudly if the density is ever rescaled to the grid.
    assert stats["covered_mass"] < 0.29
    assert density[len(density) // 2] < 0.58


def test_same_bitstring_cat_interference_is_not_replaced_by_a_mixture() -> None:
    oscillator = mode("osc")
    displacement = 0.8
    vacuum = GKPThetaState.vacuum(1)
    left = vacuum.copy().displace((-displacement, 0.0))
    right = vacuum.copy().displace((displacement, 0.0))
    coherent = SparseThetaKet(
        0,
        (oscillator,),
        {
            0: ThetaSuperposition(
                (ThetaComponent(1.0, left), ThetaComponent(1.0, right))
            )
        },
    )
    incoherent = SparseThetaKet(
        1,
        (oscillator,),
        {
            0: ThetaSuperposition((ThetaComponent(1.0, left),)),
            1: ThetaSuperposition((ThetaComponent(1.0, right),)),
        },
    )
    axis = np.linspace(-4.0, 4.0, 401)
    coherent_density, stats = coherent.quadrature_marginal(0, axis, return_stats=True)
    incoherent_density = incoherent.quadrature_marginal(0, axis)
    center = len(axis) // 2

    assert stats["pair_contractions"] == 4
    assert coherent_density[center] > 1.1 * incoherent_density[center]
    assert np.max(np.abs(coherent_density - incoherent_density)) > 0.04
