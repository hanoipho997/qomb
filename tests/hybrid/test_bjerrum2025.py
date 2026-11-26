from __future__ import annotations

import math

import numpy as np

from qomb.hybrid import AffineGaussian, QubitUnitary, ZControlledGaussian
from qomb.hybrid.papers.bjerrum2025 import (
    Bjerrum2025Parameters,
    build_ideal_program,
    centered_qft_matrix,
    figure3_cases,
    periodic_interpolant,
    qudit_x_eigenvalue,
    qudit_x_eigenvalues,
    qudit_x_weights,
    uv_matrix,
)


def test_qudit_x_binary_weights_match_centered_spectrum() -> None:
    n = 4
    weights = qudit_x_weights(n)
    direct = []
    for basis in range(1 << n):
        bits = tuple((basis >> index) & 1 for index in range(n))  # j1,...,jN
        z = np.array([1.0 - 2.0 * bit for bit in bits])
        direct.append(float(weights @ z))
        assert np.isclose(qudit_x_eigenvalue(bits), basis - ((1 << n) - 1) / 2.0)
    assert np.allclose(direct, qudit_x_eigenvalues(n))


def test_centered_qft_is_unitary() -> None:
    qft = centered_qft_matrix(4)
    assert np.allclose(qft.conj().T @ qft, np.eye(16), atol=1e-12)


def test_periodic_interpolant_returns_supplied_samples() -> None:
    rng = np.random.default_rng(1234)
    samples = rng.normal(size=8) + 1j * rng.normal(size=8)
    labels = qudit_x_eigenvalues(3)
    assert np.allclose(periodic_interpolant(samples, labels), samples, atol=1e-12)
    assert np.allclose(periodic_interpolant(samples, labels + 8.0), samples, atol=1e-12)


def test_uv_transcription_has_paper_n3_support_and_magnitudes() -> None:
    params = Bjerrum2025Parameters(3, 3.2)
    state = uv_matrix(params)[:, 0]
    support = np.flatnonzero(np.abs(state) > 1e-12)
    assert tuple(support) == (2, 3, 4, 5)
    expected_outer = math.cos(params.theta_v / 2.0) / math.sqrt(2.0)
    expected_inner = math.sin(params.theta_v / 2.0) / math.sqrt(2.0)
    assert np.allclose(np.abs(state[[2, 5]]), expected_outer)
    assert np.allclose(np.abs(state[[3, 4]]), expected_inner)


def test_uv_n3_phase_sensitive_regression_golden() -> None:
    params = Bjerrum2025Parameters(3, 3.2, phi_v=0.7, omega_v=-0.4)
    expected = np.array(
        [
            0.22897245184129594 - 0.0464150138432569j,
            0.06356633525802802 - 0.012885534077311038j,
            0.17414074834776394 + 0.03530007728108203j,
            0.6272728159144563 + 0.1271544947876444j,
            0.6272728159144563 + 0.1271544947876444j,
            0.17414074834776394 + 0.03530007728108203j,
            0.06356633525802802 - 0.012885534077311038j,
            0.22897245184129594 - 0.0464150138432569j,
        ]
    )
    assert np.allclose(uv_matrix(params)[:, 0], expected, atol=2e-15)


def test_uv_n4_figure3d_phase_and_support_regression_golden() -> None:
    params = Bjerrum2025Parameters(4, 5.0, phi_v=math.pi / 2.0, omega_v=math.pi / 2.0)
    expected = np.zeros(16, dtype=complex)
    expected[[0, 1, 6, 7, 8, 9, 14, 15]] = np.array(
        [
            0.3406692634881509 + 0.34066926348815085j,
            0.09457511783995191 + 0.0945751178399519j,
            0.09457511783995194 - 0.09457511783995193j,
            0.34066926348815096 - 0.3406692634881509j,
            0.34066926348815096 - 0.3406692634881509j,
            0.09457511783995194 - 0.09457511783995193j,
            0.09457511783995191 + 0.0945751178399519j,
            0.3406692634881509 + 0.34066926348815085j,
        ]
    )
    assert np.allclose(uv_matrix(params)[:, 0], expected, atol=2e-15)


def test_ideal_program_is_canonical_and_fully_lowered() -> None:
    params = Bjerrum2025Parameters(3, 3.2)
    program = build_ideal_program(params)
    operations = program.circuit.operations
    assert program.circuit.convention.hbar == 1.0
    assert len(operations) == 4 + 2 * params.num_qubits
    assert isinstance(operations[0], AffineGaussian)
    assert isinstance(operations[1], QubitUnitary)
    assert isinstance(operations[2], QubitUnitary)
    assert sum(isinstance(op, ZControlledGaussian) for op in operations) == 2 * params.num_qubits
    assert isinstance(operations[3 + params.num_qubits], QubitUnitary)
    assert tuple(w.label for w in operations[1].targets) == ("q3", "q2", "q1")


def test_figure3_acceptance_targets() -> None:
    cases = figure3_cases()
    assert tuple(case.panel for case in cases) == ("3a", "3b", "3c", "3d")
    assert np.isclose(cases[0].parameters.fitted_peak_width, 0.3875)
    assert np.isclose(cases[2].parameters.fitted_peak_width, 0.19375)
    assert abs(cases[0].parameters.fitted_squeezing_db - 8.2) < 0.2
    assert abs(cases[2].parameters.fitted_squeezing_db - 14.4) < 0.2
