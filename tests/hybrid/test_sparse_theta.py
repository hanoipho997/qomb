from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from scipy.special import eval_hermite, gammaln

from qomb.fock_referee import characteristic as fock_characteristic
from qomb.fock_referee import weyl_operator
from qomb.hybrid import (
    AffineGaussian,
    HybridCircuit,
    HybridProgram,
    QubitUnitary,
    SourceRef,
    SparseThetaKet,
    SparseThetaLimits,
    SparseThetaResourceError,
    ThetaComponent,
    ThetaSuperposition,
    ZControlledGaussian,
    mode,
    qubit,
)
from qomb.hybrid.backends import ThetaReferenceBackend
from qomb.hybrid.observables.wigner import wigner_grid
from qomb.hybrid.operations import z_quadrature_coupling
from qomb.state import GKPThetaState

HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)


def _fock_position_wavefunctions(cutoff: int, points: np.ndarray) -> np.ndarray:
    """``psi_n(q) = pi^-1/4 (2^n n!)^-1/2 H_n(q) exp(-q^2/2)`` at hbar=1.

    The hbar=2 form carries ``H_n(q/sqrt(2)) exp(-q^2/4)`` and a ``2 pi``
    normalization; using it here would silently widen the reference by sqrt(2).
    """

    values = np.empty((cutoff, len(points)), dtype=float)
    scaled = points
    gaussian = np.exp(-0.5 * points**2)
    for number in range(cutoff):
        log_normalization = -0.25 * np.log(np.pi) - 0.5 * (
            number * np.log(2.0) + gammaln(number + 1.0)
        )
        values[number] = (
            np.exp(log_normalization) * eval_hermite(number, scaled) * gaussian
        )
    return values


def _h_displacement_h_state(coefficient: float = 0.2) -> SparseThetaKet:
    q = qubit("q")
    oscillator = mode("osc")
    circuit = HybridCircuit(
        (q, oscillator),
        (
            QubitUnitary(HADAMARD, (q,), source=SourceRef("test-H")),
            z_quadrature_coupling(
                q,
                oscillator,
                quadrature="q",
                coefficient=coefficient,
                source=SourceRef("test-qZ"),
            ),
            QubitUnitary(HADAMARD, (q,), source=SourceRef("test-H")),
        ),
    )
    return ThetaReferenceBackend().execute(HybridProgram(circuit)).final_state


def test_h_displacement_h_matches_direct_dense_fock_reference() -> None:
    coefficient = 0.2
    state = _h_displacement_h_state(coefficient)

    cutoff = 40
    vacuum = np.eye(cutoff, dtype=complex)[:, 0]
    plus = weyl_operator(cutoff, (coefficient, 0.0)) @ vacuum
    minus = weyl_operator(cutoff, (-coefficient, 0.0)) @ vacuum
    dense_joint = HADAMARD @ (np.stack((plus, minus)) / np.sqrt(2.0))
    dense_norm = float(np.vdot(dense_joint, dense_joint).real)
    dense_rho = sum(np.outer(row, row.conjugate()) for row in dense_joint)
    beta = np.array([0.3, -0.1])

    assert np.isclose(state.norm(), dense_norm, atol=2e-12)
    assert np.isclose(
        state.characteristic(beta),
        fock_characteristic(dense_rho, beta),
        atol=2e-12,
    )
    points = np.linspace(-6.0, 6.0, 301)
    fock_wavefunctions = _fock_position_wavefunctions(cutoff, points)
    dense_branch_wavefunctions = dense_joint @ fock_wavefunctions
    dense_homodyne = np.sum(np.abs(dense_branch_wavefunctions) ** 2, axis=0)
    theta_homodyne = state.quadrature_marginal(0, points)
    assert np.max(np.abs(theta_homodyne - dense_homodyne)) < 3e-12
    assert tuple(len(branch.components) for branch in state.branches.values()) == (2, 2)


def test_qz_and_pz_choose_canonical_displacement_signs() -> None:
    q = qubit("q")
    oscillator = mode("osc")

    def after_coupling(quadrature: str, coefficient: float) -> SparseThetaKet:
        state = SparseThetaKet.vacuum(1, (oscillator,), qubit_wires=(q,))
        state.apply_qubit_unitary(QubitUnitary(HADAMARD, (q,)))
        state.apply_z_controlled_gaussian(
            z_quadrature_coupling(q, oscillator, quadrature=quadrature, coefficient=coefficient)
        )
        return state

    qz = after_coupling("q", 0.3)
    assert np.allclose(qz.branches[0].components[0].state.descriptor.a, (0.0, 0.3))
    assert np.allclose(qz.branches[1].components[0].state.descriptor.a, (0.0, -0.3))

    pz = after_coupling("p", 0.25)
    assert np.allclose(pz.branches[0].components[0].state.descriptor.a, (-0.25, 0.0))
    assert np.allclose(pz.branches[1].components[0].state.descriptor.a, (0.25, 0.0))


def test_product_z_uses_even_parity_plus_and_odd_parity_minus() -> None:
    q0, q1 = qubit("q0"), qubit("q1")
    oscillator = mode("osc")
    state = SparseThetaKet.vacuum(2, (oscillator,), qubit_wires=(q0, q1))
    state.apply_qubit_unitary(QubitUnitary(np.kron(HADAMARD, HADAMARD), (q0, q1)))
    plus = AffineGaussian(np.eye(2), np.array([0.4, 0.0]), (oscillator,))
    minus = AffineGaussian(np.eye(2), np.array([-0.4, 0.0]), (oscillator,))
    state.apply_z_controlled_gaussian(ZControlledGaussian((q0, q1), plus, minus))

    centers = {
        bitstring: float(branch.components[0].state.descriptor.a[0])
        for bitstring, branch in state.branches.items()
    }
    assert centers == {0: 0.4, 1: -0.4, 2: -0.4, 3: 0.4}


def test_qubit_unitary_retains_coherent_components_and_interference() -> None:
    coefficient = 0.2
    state = _h_displacement_h_state(coefficient)
    probabilities = state.qubit_probabilities()
    # The branches sit at p = +/- coefficient, so their separation is 2c and the
    # overlap of two vacuum-width (Var=1/2) Gaussians is exp(-separation^2/4).
    branch_overlap = np.exp(-0.25 * (2.0 * coefficient) ** 2)
    expected = np.array([(1.0 + branch_overlap) / 2.0, (1.0 - branch_overlap) / 2.0])

    assert np.allclose(probabilities, expected, atol=2e-12)
    assert not np.allclose(probabilities, (0.5, 0.5))
    assert all(len(branch.components) == 2 for branch in state.branches.values())


def test_trace_qubits_removes_cross_bitstrings_but_retains_branch_cross_terms() -> None:
    oscillator = mode("osc")
    vacuum = GKPThetaState.vacuum(1)
    branches = {
        0: ThetaSuperposition((ThetaComponent(0.5, vacuum), ThetaComponent(0.5, vacuum))),
        1: ThetaSuperposition((ThetaComponent(1.0, vacuum),)),
    }
    state = SparseThetaKet(1, (oscillator,), branches)
    mixture = state.trace_qubits()

    # The first branch has norm 1 only if its two identical components
    # interfere coherently.  The two bitstrings then add incoherently to 2.
    assert np.isclose(mixture.branches[0].norm_squared(), 1.0)
    assert np.isclose(mixture.norm(), 2.0)
    assert np.isclose(mixture.characteristic((0.0, 0.0)), 1.0)


def test_resource_limit_fails_before_qubit_branch_allocation() -> None:
    q = qubit("q")
    oscillator = mode("osc")
    state = SparseThetaKet.vacuum(
        1,
        (oscillator,),
        qubit_wires=(q,),
        limits=SparseThetaLimits(max_active_branches=1),
    )
    telemetry_before = tuple(state.telemetry)

    with pytest.raises(SparseThetaResourceError, match="active_branches=2") as exc_info:
        state.apply_qubit_unitary(QubitUnitary(HADAMARD, (q,)))

    assert exc_info.value.availability.value == "resource_limit"
    assert tuple(state.branches) == (0,)
    assert tuple(state.telemetry) == telemetry_before


def test_query_resource_limit_fails_without_mutating_state() -> None:
    oscillator = mode("osc")
    state = SparseThetaKet.vacuum(
        0,
        (oscillator,),
        limits=SparseThetaLimits(max_query_points=4),
    )
    telemetry_before = tuple(state.telemetry)

    with pytest.raises(SparseThetaResourceError, match="query_points=5"):
        state.quadrature_marginal(0, np.linspace(-1.0, 1.0, 5))

    assert tuple(state.telemetry) == telemetry_before


# ----------------------------------------------- exact Gaussian coalescing


def _displaced_vacuum(steps: Sequence[Sequence[float]]) -> GKPThetaState:
    """Return the vacuum displaced by ``steps``, applied in the order given."""

    state = GKPThetaState.vacuum(1)
    for step in steps:
        state.displace(list(step))
    return state


def _two_path_superposition(dq: float, dp: float) -> ThetaSuperposition:
    """Return ``(|q then p> + |p then q>)/sqrt(2)`` as one coherent branch.

    Both paths land on the *same* Gaussian -- equal mean and covariance -- and
    differ only by the Weyl phase of the noncommuting displacements, which the
    descriptor carries in its scalar exponent ``c``.
    """

    return ThetaSuperposition(
        (
            ThetaComponent(
                1.0 / np.sqrt(2.0), _displaced_vacuum(((dq, 0.0), (0.0, dp)))
            ),
            ThetaComponent(
                1.0 / np.sqrt(2.0), _displaced_vacuum(((0.0, dp), (dq, 0.0)))
            ),
        )
    )


def test_coalescing_preserves_the_weyl_phase_of_noncommuting_displacements() -> None:
    """D(q)D(p) and D(p)D(q) reach one Gaussian but differ by a Weyl phase.

    Coalescing must merge them *and* keep the relative phase.  Dropping the
    phase would leave the endpoint in place but change its amplitude, so this
    is the test that a merge cannot pass by accident.
    """

    dq, dp = 0.7, 1.3
    superposition = _two_path_superposition(dq, dp)

    left, right = superposition.components
    # Guard the premise: the two paths must genuinely differ by a phase, or
    # the test would be asserting nothing.
    assert np.array_equal(left.state.descriptor.a, right.state.descriptor.a)
    phase_gap = complex(left.state.descriptor.c) - complex(right.state.descriptor.c)
    assert phase_gap.real == pytest.approx(0.0, abs=1e-15)
    assert phase_gap.imag == pytest.approx(dq * dp, abs=1e-15)

    merged = superposition.coalesce_exact_gaussian_components()
    assert len(merged.components) == 1

    # The endpoint's total amplitude ``sum_i coeff_i exp(c_i)`` is what the
    # merge must conserve.  Stating it this way is independent of which member
    # the implementation picks as its rescaling reference.
    def amplitude(components) -> complex:
        return sum(
            complex(item.coefficient) * np.exp(complex(item.state.descriptor.c))
            for item in components
        )

    # Analytically: (1/sqrt(2))(e^{+i.theta/2} + e^{-i.theta/2}) = sqrt(2) cos(theta/2),
    # with theta = dq.dp the Weyl phase between the two orders.
    theta = dq * dp
    expected = np.sqrt(2.0) * np.cos(theta / 2.0)
    assert amplitude(merged.components) == pytest.approx(complex(expected), abs=1e-15)
    assert amplitude(merged.components) == pytest.approx(
        amplitude(superposition.components), abs=1e-15
    )
    # A phase-blind sum would give sqrt(2); the Weyl phase is what suppresses it.
    assert abs(amplitude(merged.components)) < np.sqrt(2.0) - 1e-3


def test_coalescing_leaves_norm_and_characteristic_invariant() -> None:
    """Coalescing is an algebraic identity, so no observable may move."""

    superposition = _two_path_superposition(0.7, 1.3)
    merged = superposition.coalesce_exact_gaussian_components()
    assert len(superposition.components) == 2
    assert len(merged.components) == 1

    assert merged.norm_squared() == pytest.approx(
        superposition.norm_squared(), rel=1e-14
    )

    before = SparseThetaKet(0, (mode("osc"),), {0: superposition})
    after = SparseThetaKet(0, (mode("osc"),), {0: merged})
    for beta in ((0.0, 0.0), (0.4, 0.0), (0.0, 0.9), (-1.1, 0.6), (2.0, -1.7)):
        assert after.characteristic(beta, normalize=True) == pytest.approx(
            before.characteristic(beta, normalize=True), abs=1e-14
        )


def test_coalescing_leaves_homodyne_and_wigner_invariant() -> None:
    """The two costliest queries must not notice the reduction either."""

    superposition = _two_path_superposition(0.7, 1.3)
    before = SparseThetaKet(0, (mode("osc"),), {0: superposition})
    # coalesce_exact_gaussian_components commits to self, like every other
    # SparseThetaKet operation, so the uncoalesced state lives on a copy.
    after = before.copy().coalesce_exact_gaussian_components()
    assert before.trace_qubits().theta_components == 2
    assert after.trace_qubits().theta_components == 1

    points = np.linspace(-5.0, 5.0, 81)
    for angle in (0.0, 0.5 * np.pi):
        assert np.max(
            np.abs(
                after.quadrature_marginal(0, points, angle=angle)
                - before.quadrature_marginal(0, points, angle=angle)
            )
        ) <= 1e-14

    # wigner_grid coalesces by default, so the uncoalesced contraction has to be
    # requested explicitly; otherwise both calls would do identical work and the
    # comparison would be vacuous.
    grid_raw = wigner_grid(
        before, characteristic_cutoff=6.0, grid_points=64, coalesce=False
    )
    grid_merged = wigner_grid(
        before, characteristic_cutoff=6.0, grid_points=64, coalesce=True
    )
    assert np.max(np.abs(grid_merged.wigner - grid_raw.wigner)) <= 1e-14

    # ...and the reduction is real: P = sum_b n_b^2 genuinely falls, 4 -> 1.
    raw_pairs = grid_raw.diagnostics["resource_preflight"]["pair_contractions_per_point_P"]
    merged_pairs = grid_merged.diagnostics["resource_preflight"][
        "pair_contractions_per_point_P"
    ]
    assert (raw_pairs, merged_pairs) == (4, 1)


def test_near_equal_gaussian_descriptors_do_not_merge() -> None:
    """Structural equality is exact: a 1e-13 gap is a different endpoint.

    Merging near-equal descriptors would silently fabricate an endpoint the
    circuit never produced, so the comparison must never soften to allclose.
    """

    superposition = ThetaSuperposition(
        (
            ThetaComponent(0.5, _displaced_vacuum(((1.0, 0.0),))),
            ThetaComponent(0.5, _displaced_vacuum(((1.0 + 1e-13, 0.0),))),
        )
    )
    merged = superposition.coalesce_exact_gaussian_components()
    assert len(merged.components) == 2


def test_coalescing_never_merges_across_qubit_branches() -> None:
    """Identical Gaussians in different bitstrings are not the same ket."""

    q = qubit("q")
    oscillator = mode("osc")
    same = _displaced_vacuum(((0.6, 0.0),))
    state = SparseThetaKet(
        1,
        (oscillator,),
        {
            0: ThetaSuperposition((ThetaComponent(1.0 / np.sqrt(2.0), same),)),
            1: ThetaSuperposition((ThetaComponent(1.0 / np.sqrt(2.0), same),)),
        },
        qubit_wires=(q,),
    )
    merged = state.coalesce_exact_gaussian_components()
    assert sorted(merged.branches) == [0, 1]
    assert all(len(s.components) == 1 for s in merged.branches.values())
    assert merged.trace_qubits().theta_components == 2


def test_labelled_comb_components_are_never_coalesced() -> None:
    """Labelled/pinned theta descriptors are passed through untouched.

    Two comb descriptors can be structurally different yet semantically equal,
    and no canonicalization for them has been established, so they are
    ineligible by construction rather than by a comparison that might succeed.
    """

    comb = GKPThetaState.qunaught(beta=0.3, kmax=4)
    assert tuple(comb.descriptor.kmax) != ()  # premise: genuinely labelled

    superposition = ThetaSuperposition(
        (
            ThetaComponent(0.5, comb),
            ThetaComponent(0.5, comb),
        )
    )
    merged = superposition.coalesce_exact_gaussian_components()
    assert len(merged.components) == 2
    assert all(
        tuple(component.state.descriptor.kmax) == (4,)
        for component in merged.components
    )
