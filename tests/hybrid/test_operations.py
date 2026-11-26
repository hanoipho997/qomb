"""Convention locks for the phase-space ISA constructors (WP1).

Every test here is pure affine/unitary algebra.  The physical validation of the
same conventions against analytic coherent/cat oracles lives in
``test_measurements.py``, ``test_hybrid_wigner.py``, and
``test_liu2026_fig27.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from qomb.gates import beamsplitter as canonical_beamsplitter
from qomb.gates import j_matrix
from qomb.hybrid import (
    beamsplitter,
    computational_conditional_displacement,
    hadamard,
    mode,
    qubit,
    qubit_rotation,
    z_conditioned_displacement,
    z_quadrature_coupling,
)

ANCILLA = qubit("q")
MODE_A = mode("a")
MODE_B = mode("b")

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)


@pytest.mark.parametrize(
    "alpha",
    [0.0, 2.0, -1.3, 1.0j, -0.7j, 2.0 + 0.0j, 1.2 - 0.9j, -0.4 + 2.5j],
)
def test_cd_branches_translate_by_sqrt_two_times_the_coherent_label(alpha):
    """``CD(alpha)`` must displace ``|0>`` to ``+alpha`` and ``|1>`` to ``-alpha``."""

    op = z_conditioned_displacement(ANCILLA, MODE_A, alpha)
    expected = np.sqrt(2.0) * np.array([complex(alpha).real, complex(alpha).imag])

    assert op.controls == (ANCILLA,)
    assert op.targets == (MODE_A,)
    # Both branches are pure translations.
    np.testing.assert_allclose(op.plus.matrix, np.eye(2), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(op.minus.matrix, np.eye(2), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(op.plus.displacement, expected, atol=1e-15)
    np.testing.assert_allclose(op.minus.displacement, -expected, atol=1e-15)


def test_cd_is_the_symmetric_special_case_of_dc():
    alpha = 1.2 - 0.9j
    symmetric = z_conditioned_displacement(ANCILLA, MODE_A, alpha)
    asymmetric = computational_conditional_displacement(ANCILLA, MODE_A, alpha, -alpha)
    np.testing.assert_allclose(symmetric.plus.displacement, asymmetric.plus.displacement, atol=0.0)
    np.testing.assert_allclose(symmetric.minus.displacement, asymmetric.minus.displacement, atol=0.0)


def test_dc_branches_are_independent():
    """The asymmetric constructor must not force ``alpha1 = -alpha0``."""

    op = computational_conditional_displacement(ANCILLA, MODE_A, 1.0 + 2.0j, 0.5j)
    np.testing.assert_allclose(
        op.plus.displacement, np.sqrt(2.0) * np.array([1.0, 2.0]), atol=1e-15
    )
    np.testing.assert_allclose(
        op.minus.displacement, np.sqrt(2.0) * np.array([0.0, 0.5]), atol=1e-15
    )


def test_dc_accepts_an_explicit_zero_branch():
    """Guard against the upstream ``beta or -alpha`` bug reported in the handoff.

    Bosonic Qiskit's ``CVOperators.cd`` selects its second branch with
    ``beta or -alpha``, so an explicit ``beta=0`` is silently replaced by
    ``-alpha``.  A zero second branch must stay zero here.
    """

    op = computational_conditional_displacement(ANCILLA, MODE_A, 2.0, 0.0)
    np.testing.assert_allclose(
        op.plus.displacement, np.sqrt(2.0) * np.array([2.0, 0.0]), atol=1e-15
    )
    np.testing.assert_allclose(op.minus.displacement, [0.0, 0.0], atol=1e-15)


@pytest.mark.parametrize("coefficient", [0.0, 0.75, -1.4])
def test_cd_matches_the_existing_z_quadrature_coupling_convention(coefficient):
    """Lock the new constructor against the pre-existing canonical coupling.

    ``exp(i c q Z)`` shifts ``p`` by ``+c`` on the ``Z=+1`` branch, which is
    exactly ``CD(i c/sqrt(2))``.  Likewise ``exp(i c p Z)`` shifts ``q`` by
    ``-c``, which is ``CD(-c/sqrt(2))``.
    """

    q_coupling = z_quadrature_coupling(ANCILLA, MODE_A, quadrature="q", coefficient=coefficient)
    from_cd_q = z_conditioned_displacement(ANCILLA, MODE_A, 1.0j * coefficient / np.sqrt(2.0))
    np.testing.assert_allclose(from_cd_q.plus.displacement, q_coupling.plus.displacement, atol=1e-15)
    np.testing.assert_allclose(from_cd_q.minus.displacement, q_coupling.minus.displacement, atol=1e-15)

    p_coupling = z_quadrature_coupling(ANCILLA, MODE_A, quadrature="p", coefficient=coefficient)
    from_cd_p = z_conditioned_displacement(ANCILLA, MODE_A, -coefficient / np.sqrt(2.0) + 0.0j)
    np.testing.assert_allclose(from_cd_p.plus.displacement, p_coupling.plus.displacement, atol=1e-15)
    np.testing.assert_allclose(from_cd_p.minus.displacement, p_coupling.minus.displacement, atol=1e-15)


def test_cd_composition_and_inverse():
    """``CD(alpha) CD(-alpha)`` is the identity branch-by-branch."""

    alpha = 0.8 - 1.7j
    forward = z_conditioned_displacement(ANCILLA, MODE_A, alpha)
    inverse = z_conditioned_displacement(ANCILLA, MODE_A, -alpha)
    np.testing.assert_allclose(
        forward.plus.displacement + inverse.plus.displacement, np.zeros(2), atol=1e-15
    )
    np.testing.assert_allclose(
        forward.minus.displacement + inverse.minus.displacement, np.zeros(2), atol=1e-15
    )


def test_cd_rejects_mistyped_wires():
    with pytest.raises(ValueError):
        z_conditioned_displacement(MODE_A, MODE_B, 1.0)  # control must be a qubit
    with pytest.raises(ValueError):
        z_conditioned_displacement(ANCILLA, ANCILLA, 1.0)  # target must be a mode
    with pytest.raises(ValueError):
        z_conditioned_displacement(ANCILLA, MODE_A, complex(np.inf, 0.0))


@pytest.mark.parametrize("phi", [0.0, 0.6, np.pi / 2, -1.25])
def test_qubit_rotation_half_angle_and_axis(phi):
    """``R_phi(theta) = exp[-i theta/2 (cos phi X + sin phi Y)]``."""

    for theta in (0.0, 0.4, np.pi / 2, np.pi, 2.7):
        axis = np.cos(phi) * PAULI_X + np.sin(phi) * PAULI_Y
        expected = (
            np.cos(theta / 2.0) * np.eye(2) - 1.0j * np.sin(theta / 2.0) * axis
        )
        np.testing.assert_allclose(
            qubit_rotation(ANCILLA, theta, phi).matrix, expected, atol=1e-14
        )


def test_qubit_rotation_pi_is_minus_i_times_the_axis_pauli():
    """The half-angle convention is observable: ``R_0(pi) = -iX``, not ``X``."""

    np.testing.assert_allclose(qubit_rotation(ANCILLA, np.pi, 0.0).matrix, -1.0j * PAULI_X, atol=1e-14)
    np.testing.assert_allclose(
        qubit_rotation(ANCILLA, np.pi, np.pi / 2).matrix, -1.0j * PAULI_Y, atol=1e-14
    )
    np.testing.assert_allclose(qubit_rotation(ANCILLA, 0.0, 0.9).matrix, np.eye(2), atol=1e-14)


def test_qubit_rotation_composes_additively_about_a_fixed_axis():
    phi = 0.37
    first = qubit_rotation(ANCILLA, 0.8, phi).matrix
    second = qubit_rotation(ANCILLA, 1.5, phi).matrix
    combined = qubit_rotation(ANCILLA, 2.3, phi).matrix
    np.testing.assert_allclose(second @ first, combined, atol=1e-14)


def test_hadamard_is_an_involution():
    matrix = hadamard(ANCILLA).matrix
    np.testing.assert_allclose(matrix @ matrix, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=0.0)


@pytest.mark.parametrize("theta", [0.0, 0.3, 1.0, np.pi / 2, np.pi, 2.3])
@pytest.mark.parametrize("phi", [0.0, 0.4, np.pi / 2, -1.1])
def test_beamsplitter_is_symplectic_and_undisplaced(theta, phi):
    op = beamsplitter(MODE_A, MODE_B, theta, phi)
    # AffineGaussian.__post_init__ already rejects a non-symplectic matrix at
    # 1e-10; re-assert it here at machine precision so the gate is explicit.
    omega = j_matrix(2)
    np.testing.assert_allclose(op.matrix.T @ omega @ op.matrix, omega, atol=1e-14)
    np.testing.assert_allclose(op.displacement, np.zeros(4), atol=0.0)
    assert op.targets == (MODE_A, MODE_B)


@pytest.mark.parametrize("theta", [0.3, 1.0, np.pi / 2, 2.0])
def test_beamsplitter_reduces_to_the_repository_real_mixing_at_phi_half_pi(theta):
    """``BS(theta, pi/2)`` equals canonical ``beamsplitter(theta/2)``.

    This pins both the half-angle convention and the beam-splitter phase
    against a gate that predates this work package.
    """

    got = beamsplitter(MODE_A, MODE_B, theta, np.pi / 2).matrix
    want = canonical_beamsplitter(2, 0, 1, theta / 2.0)
    np.testing.assert_allclose(got, want, atol=1e-14)


@pytest.mark.parametrize(
    ("theta", "phi", "alpha", "beta"),
    [
        (0.3, 0.0, 0.2 + 0.7j, -0.4 + 0.1j),
        (1.1, 0.63, -0.8 + 0.3j, 0.5 - 0.9j),
        (np.pi / 2, -1.2, 1.0 - 0.2j, -0.6 - 0.4j),
    ],
)
def test_beamsplitter_matches_liu_source_heisenberg_action(theta, phi, alpha, beta):
    """Lock arbitrary ``phi`` to Liu v3 Box IV.4, Eqs. ``athetaphi``/``bthetaphi``."""

    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    expected_a = c * alpha - 1.0j * s * np.exp(1.0j * phi) * beta
    expected_b = c * beta - 1.0j * s * np.exp(-1.0j * phi) * alpha
    initial_qqpp = np.sqrt(2.0) * np.array(
        [alpha.real, beta.real, alpha.imag, beta.imag]
    )
    expected_qqpp = np.sqrt(2.0) * np.array(
        [expected_a.real, expected_b.real, expected_a.imag, expected_b.imag]
    )

    got_qqpp = beamsplitter(MODE_A, MODE_B, theta, phi).matrix @ initial_qqpp
    np.testing.assert_allclose(got_qqpp, expected_qqpp, atol=1e-14)


@pytest.mark.parametrize("theta", [0.4, 1.2])
@pytest.mark.parametrize("phi", [0.0, 0.7])
def test_beamsplitter_inverse_is_the_negated_angle(theta, phi):
    forward = beamsplitter(MODE_A, MODE_B, theta, phi).matrix
    backward = beamsplitter(MODE_A, MODE_B, -theta, phi).matrix
    np.testing.assert_allclose(backward @ forward, np.eye(4), atol=1e-14)


@pytest.mark.parametrize("theta", [0.4, 1.2, np.pi / 2])
@pytest.mark.parametrize("phi", [0.0, 0.7, -1.3])
def test_beamsplitter_wire_swap_is_equivalent_to_negating_phi(theta, phi):
    """Wire order is load-bearing: swapping ``a`` and ``b`` flips ``phi``."""

    swap = np.eye(4)
    swap[[0, 1]] = swap[[1, 0]]
    swap[[2, 3]] = swap[[3, 2]]
    swapped = beamsplitter(MODE_B, MODE_A, theta, phi)
    reference = beamsplitter(MODE_A, MODE_B, theta, -phi)
    assert swapped.targets == (MODE_B, MODE_A)
    np.testing.assert_allclose(swapped.matrix, swap @ reference.matrix @ swap, atol=1e-14)


def test_beamsplitter_composes_additively_at_fixed_phi():
    phi = 0.55
    first = beamsplitter(MODE_A, MODE_B, 0.6, phi).matrix
    second = beamsplitter(MODE_A, MODE_B, 0.9, phi).matrix
    combined = beamsplitter(MODE_A, MODE_B, 1.5, phi).matrix
    np.testing.assert_allclose(second @ first, combined, atol=1e-14)


def test_beamsplitter_rejects_bad_wires():
    with pytest.raises(ValueError):
        beamsplitter(MODE_A, MODE_A, 0.5, 0.0)
    with pytest.raises(ValueError):
        beamsplitter(MODE_A, ANCILLA, 0.5, 0.0)


def test_constructors_retain_source_provenance():
    assert z_conditioned_displacement(ANCILLA, MODE_A, 2.0).source.name == "z-conditioned-displacement"
    assert "CD(" in z_conditioned_displacement(ANCILLA, MODE_A, 2.0).source.detail
    assert (
        computational_conditional_displacement(ANCILLA, MODE_A, 1.0, 0.0).source.name
        == "computational-conditional-displacement"
    )
    rotation_source = qubit_rotation(ANCILLA, 0.5, 0.2).source
    assert rotation_source.name == "qubit-rotation"
    assert rotation_source.version == "arXiv:2407.10381v3"
    assert "Table A.1 / Eq. rot" in rotation_source.detail

    beamsplitter_source = beamsplitter(MODE_A, MODE_B, 0.5, 0.2).source
    assert beamsplitter_source.name == "beamsplitter"
    assert beamsplitter_source.version == "arXiv:2407.10381v3"
    assert "Box IV.4 / Eqs. eq:BSgateunitary" in beamsplitter_source.detail
