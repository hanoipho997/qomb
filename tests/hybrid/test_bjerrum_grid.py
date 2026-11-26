from __future__ import annotations

import math

import numpy as np

from qomb.hybrid.backends import ThetaReferenceBackend
from qomb.hybrid.papers.bjerrum2025 import (
    Bjerrum2025Parameters,
    build_ideal_program,
    periodic_interpolant,
    qudit_x_eigenvalues,
    uv_matrix,
)
from qomb.hybrid.referees.bjerrum_grid import (
    BjerrumGridState,
    compare_grid_to_sparse_theta,
)


def test_eq21_branch_wavefunctions_are_transcribed_directly() -> None:
    parameters = Bjerrum2025Parameters(3, 3.2)
    grid = BjerrumGridState.from_box(parameters, half_width=16.0, points=1601)
    q = np.array([-1.25, 0.0, 0.9])
    actual = grid.branch_wavefunctions(q)

    samples = uv_matrix(parameters)[:, 0]
    interpolation = periodic_interpolant(
        samples,
        parameters.dimension * q / parameters.peak_spacing,
    )
    labels = qudit_x_eigenvalues(parameters.num_qubits)
    shifts = labels * parameters.peak_spacing / parameters.dimension
    normalization = (math.pi * parameters.envelope_width**2) ** -0.25
    expected = normalization * np.exp(
        -0.5
        * ((q[None, :] - shifts[:, None]) / parameters.envelope_width) ** 2
    ) * interpolation[None, :]
    assert np.allclose(actual, expected, atol=2e-15)


def test_eq24_norm_characteristic_and_purity_converge_with_box() -> None:
    parameters = Bjerrum2025Parameters(3, 3.2)
    coarse = BjerrumGridState.from_box(parameters, half_width=12.0, points=1201)
    fine = BjerrumGridState.from_box(parameters, half_width=20.0, points=2001)

    assert abs(fine.raw_norm - 1.0) < 2e-13
    assert abs(coarse.raw_norm - fine.raw_norm) < 2e-7
    assert abs(coarse.purity() - fine.purity()) < 5e-7
    for beta in ((0.0, 0.0), (0.2, 0.0), (0.0, 0.15), (0.12, -0.08)):
        assert abs(coarse.characteristic(beta) - fine.characteristic(beta)) < 2e-7


def test_n3_eq24_reduced_state_matches_sparse_theta() -> None:
    parameters = Bjerrum2025Parameters(3, 3.2)
    grid = BjerrumGridState.from_box(parameters, half_width=20.0, points=2001)
    theta = ThetaReferenceBackend().execute(build_ideal_program(parameters)).final_state
    comparison = compare_grid_to_sparse_theta(
        grid,
        theta,
        q_kernel=np.linspace(-10.0, 10.0, 401),
        characteristic_betas=((0.0, 0.0), (0.2, 0.0), (0.0, 0.15), (0.12, -0.08)),
    )

    assert abs(comparison.grid_norm - comparison.theta_norm) < 3e-12
    assert comparison.reduced_kernel_relative_l2 < 2e-12
    assert comparison.homodyne_max_abs < 2e-12
    assert comparison.homodyne_l1 < 2e-12
    assert comparison.purity_abs_error < 2e-12
    assert comparison.characteristic_max_abs < 3e-12


def test_fidelity_fit_recovers_paper_delta_and_envelope_scaling() -> None:
    fits = []
    for parameters, half_width, points in (
        (Bjerrum2025Parameters(3, 3.2), 20.0, 2001),
        (Bjerrum2025Parameters(4, 10.0 ** (14.0 / 20.0)), 30.0, 3001),
    ):
        fit = BjerrumGridState.from_box(
            parameters,
            half_width=half_width,
            points=points,
        ).fit_approximate_gkp()
        assert fit.success
        assert abs(fit.delta / parameters.fitted_peak_width - 1.0) < 0.02
        assert abs(fit.kappa / parameters.envelope_kappa - 1.0) < 0.06
        assert abs(fit.fixed_kappa_delta / parameters.fitted_peak_width - 1.0) < 0.02
        assert fit.fixed_kappa_fidelity_loss < 0.002
        fits.append(fit)

    assert abs(fits[0].delta / fits[1].delta - 2.0) < 0.03


def test_eq24_wigner_has_correct_q_marginal() -> None:
    parameters = Bjerrum2025Parameters(3, 3.2)
    grid = BjerrumGridState.from_box(parameters, half_width=18.0, points=1801)
    q = np.linspace(-5.0, 5.0, 17)
    p = np.linspace(-12.0, 12.0, 241)
    wigner = grid.wigner(q, p, y_half_width=13.0, y_points=1001)
    marginal = np.trapezoid(wigner.values, p, axis=1)
    assert np.max(np.abs(marginal - grid.q_density(q))) < 2e-5
