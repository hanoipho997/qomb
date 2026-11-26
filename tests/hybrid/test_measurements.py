"""Exact terminal projection, postselection, and the Figure 27 branches (WP2).

Gates (from the execution plan):

* branch probability absolute error ``<= 2e-12``;
* conditional characteristic max absolute error on ``B`` ``<= 2e-10``;
* X/Z nonselective characteristic max absolute difference on ``B`` ``<= 1e-11``.

``B = {-1,-0.5,0,0.5,1} x {-1,-0.5,0,0.5,1}`` in canonical one-mode
characteristic coordinates.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from qomb.hybrid import (
    SparseThetaKet,
    hadamard,
    mode,
    qubit,
    z_conditioned_displacement,
)
from qomb.hybrid.measurements import (
    MeasurementBranch,
    pauli_basis_ket,
    pauli_eigenvector,
    postselect_qubits,
    projective_measurement,
)
from qomb.hybrid.referees import cat_wigner as ref

PROBE_AXIS = (-1.0, -0.5, 0.0, 0.5, 1.0)
PROBE_SET = np.array(list(itertools.product(PROBE_AXIS, PROBE_AXIS)), dtype=float)

PROBABILITY_TOL = 2e-12
CHARACTERISTIC_TOL = 2e-10
NONSELECTIVE_TOL = 1e-11

ALPHAS = [1.2, 1.4, 2.0]


def _fig27_state(alpha: complex, *, extra_qubits: int = 0):
    """Return the Figure 27 state ``H -> CD(alpha) -> H`` on the first qubit."""

    ancilla = qubit("anc")
    spectators = tuple(qubit(f"spec{i}") for i in range(extra_qubits))
    oscillator = mode("osc")
    wires = (ancilla,) + spectators
    state = SparseThetaKet.vacuum(len(wires), (oscillator,), qubit_wires=wires)
    state.apply_qubit_unitary(hadamard(ancilla))
    state.apply_z_controlled_gaussian(z_conditioned_displacement(ancilla, oscillator, alpha))
    state.apply_qubit_unitary(hadamard(ancilla))
    return state, ancilla, spectators, oscillator


def _branch(state, ancilla, basis, outcome) -> MeasurementBranch:
    return next(
        b
        for b in projective_measurement(state, (ancilla,), bases=(basis,))
        if b.outcome == (outcome,)
    )


# --------------------------------------------------------------------------
# Basis helpers
# --------------------------------------------------------------------------


def test_pauli_eigenvectors_are_the_textbook_vectors():
    np.testing.assert_allclose(pauli_eigenvector("Z", +1), [1, 0], atol=0)
    np.testing.assert_allclose(pauli_eigenvector("Z", -1), [0, 1], atol=0)
    np.testing.assert_allclose(pauli_eigenvector("X", +1), np.array([1, 1]) / math.sqrt(2), atol=1e-15)
    np.testing.assert_allclose(pauli_eigenvector("X", -1), np.array([1, -1]) / math.sqrt(2), atol=1e-15)
    np.testing.assert_allclose(
        pauli_eigenvector("Y", +1), np.array([1, 1j]) / math.sqrt(2), atol=1e-15
    )


def test_pauli_eigenvalues_are_not_bit_values():
    """``{0,1}`` are computational bit values, never Pauli eigenvalues."""

    for bad in (0, 1, 2, +2, -0):
        if bad in (+1, -1):
            continue
        with pytest.raises(ValueError, match="eigenvalue"):
            pauli_eigenvector("Z", bad)


def test_pauli_basis_ket_is_most_significant_qubit_first():
    ket = pauli_basis_ket(("Z", "Z"), (-1, +1))  # |1> tensor |0> = index 0b10
    expected = np.zeros(4, dtype=complex)
    expected[0b10] = 1.0
    np.testing.assert_allclose(ket, expected, atol=1e-15)


# --------------------------------------------------------------------------
# Figure 27 branch contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", ALPHAS)
def test_figure27_branch_probabilities_match_the_source_contract(alpha):
    """X: 1/2 and 1/2.  Z: ``(1 +/- exp(-2|alpha|^2))/2`` with even at ``+1``."""

    state, ancilla, _, _ = _fig27_state(alpha)
    suppression = math.exp(-2.0 * abs(alpha) ** 2)

    assert _branch(state, ancilla, "X", +1).probability == pytest.approx(0.5, abs=PROBABILITY_TOL)
    assert _branch(state, ancilla, "X", -1).probability == pytest.approx(0.5, abs=PROBABILITY_TOL)
    assert _branch(state, ancilla, "Z", +1).probability == pytest.approx(
        (1.0 + suppression) / 2.0, abs=PROBABILITY_TOL
    )
    assert _branch(state, ancilla, "Z", -1).probability == pytest.approx(
        (1.0 - suppression) / 2.0, abs=PROBABILITY_TOL
    )


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_enumerated_branch_probabilities_sum_to_one(alpha, basis):
    state, ancilla, _, _ = _fig27_state(alpha)
    branches = projective_measurement(state, (ancilla,), bases=(basis,))
    assert len(branches) == 2
    assert sum(b.probability for b in branches) == pytest.approx(1.0, abs=PROBABILITY_TOL)
    assert all(b.diagnostics["outcome_complete"] for b in branches)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize(
    "basis,outcome,kind",
    [("X", +1, "plus"), ("X", -1, "minus"), ("Z", +1, "even"), ("Z", -1, "odd")],
)
def test_conditional_states_match_the_analytic_characteristic(alpha, basis, outcome, kind):
    """The odd cat belongs to ``M_Z=-1``.

    The journal screenshot's odd-cat sentence repeats ``M_Z=+1``; the circuit
    algebra and the arXiv v3 caption give odd parity for ``M_Z=-1``, and this
    test locks that to the algebra rather than to the screenshot.
    """

    state, ancilla, _, _ = _fig27_state(alpha)
    branch = _branch(state, ancilla, basis, outcome)
    expected_state = {
        "plus": lambda: ref.coherent_state(alpha),
        "minus": lambda: ref.coherent_state(-alpha),
        "even": lambda: ref.cat_state(alpha, "even"),
        "odd": lambda: ref.cat_state(alpha, "odd"),
    }[kind]()

    got = branch.normalized_state().characteristic_many(PROBE_SET, normalize=False)
    want = ref.characteristic(expected_state, PROBE_SET)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


@pytest.mark.parametrize("alpha", ALPHAS)
def test_x_and_z_nonselective_reconstructions_agree(alpha):
    """``sum_m p(m|X) rho(m|X) = sum_m p(m|Z) rho(m|Z) = (|a><a|+|-a><-a|)/2``.

    Summing the *subnormalized* branch characteristics is exactly the
    nonselective average, because ``chi_sub = p * chi_normalized``.
    """

    state, ancilla, _, _ = _fig27_state(alpha)

    def reconstruct(basis: str) -> np.ndarray:
        total = np.zeros(PROBE_SET.shape[0], dtype=complex)
        for branch in projective_measurement(state, (ancilla,), bases=(basis,)):
            total += branch.subnormalized_state.characteristic_many(PROBE_SET, normalize=False)
        return total

    from_x = reconstruct("X")
    from_z = reconstruct("Z")
    assert np.max(np.abs(from_x - from_z)) < NONSELECTIVE_TOL

    analytic = 0.5 * (
        ref.characteristic(ref.coherent_state(alpha), PROBE_SET)
        + ref.characteristic(ref.coherent_state(-alpha), PROBE_SET)
    )
    assert np.max(np.abs(from_x - analytic)) < CHARACTERISTIC_TOL
    assert np.max(np.abs(from_z - analytic)) < CHARACTERISTIC_TOL


@pytest.mark.parametrize("alpha", ALPHAS)
def test_x_branch_survives_only_by_coherent_cancellation(alpha):
    """The X branches must cancel one coherent lobe, not average two.

    ``<+|Psi> = |alpha>/sqrt(2)``: the ``|-alpha>`` components cancel exactly.
    The projected branch deliberately keeps all four theta components, so a
    probability of ``1/2`` is only reachable if the cross terms are retained.
    An incoherent mixture would give ``1``.
    """

    state, ancilla, _, _ = _fig27_state(alpha)
    branch = _branch(state, ancilla, "X", +1)
    assert branch.diagnostics["coherent_components"] == 4
    assert branch.diagnostics["cross_terms_preserved"] is True
    assert branch.probability == pytest.approx(0.5, abs=PROBABILITY_TOL)
    assert branch.probability < 0.75  # an incoherent reduction would give 1.0


# --------------------------------------------------------------------------
# Partial-register measurement
# --------------------------------------------------------------------------


def test_measuring_an_idle_spectator_preserves_the_ancilla_coherence():
    """Measuring an unentangled spectator must not disturb the ancilla.

    After tracing the spectator away, the ancilla's X branches must still be
    the exact Figure 27 branches; a decohered ancilla would still give 1/2
    probabilities but the wrong conditional oscillator state.
    """

    alpha = 2.0
    state, ancilla, spectators, _ = _fig27_state(alpha, extra_qubits=1)
    spectator = spectators[0]

    branches = projective_measurement(state, (spectator,), bases=("X",))
    assert len(branches) == 2
    for branch in branches:
        # |0> = (|+> + |->)/sqrt(2): each spectator outcome has probability 1/2.
        assert branch.probability == pytest.approx(0.5, abs=PROBABILITY_TOL)
        assert branch.surviving_qubit_wires == (ancilla,)
        assert branch.measured_wires == (spectator,)

        survivor = branch.normalized_state()
        assert survivor.num_qubits == 1
        plus = next(
            b
            for b in projective_measurement(survivor, (ancilla,), bases=("X",))
            if b.outcome == (+1,)
        )
        assert plus.probability == pytest.approx(0.5, abs=PROBABILITY_TOL)
        got = plus.normalized_state().characteristic_many(PROBE_SET, normalize=False)
        want = ref.characteristic(ref.coherent_state(alpha), PROBE_SET)
        assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


def test_measuring_a_spectator_in_z_leaves_the_ancilla_branch_untouched():
    alpha = 1.4
    state, ancilla, spectators, _ = _fig27_state(alpha, extra_qubits=1)
    branches = {
        b.outcome[0]: b for b in projective_measurement(state, (spectators[0],), bases=("Z",))
    }
    # The spectator is |0>, so Z=+1 is certain.
    assert branches[+1].probability == pytest.approx(1.0, abs=PROBABILITY_TOL)
    assert branches[-1].probability == pytest.approx(0.0, abs=PROBABILITY_TOL)
    assert not branches[-1].is_supported


def test_two_qubit_measurement_enumerates_all_four_branches():
    state, ancilla, spectators, _ = _fig27_state(2.0, extra_qubits=1)
    branches = projective_measurement(state, (ancilla, spectators[0]), bases=("Z", "Z"))
    assert len(branches) == 4
    assert [b.outcome for b in branches] == [(+1, +1), (+1, -1), (-1, +1), (-1, -1)]
    assert sum(b.probability for b in branches) == pytest.approx(1.0, abs=PROBABILITY_TOL)
    for branch in branches:
        assert branch.surviving_qubit_wires == ()


def test_nondestructive_measurement_keeps_the_measured_wire():
    alpha = 2.0
    state, ancilla, _, _ = _fig27_state(alpha)
    branch = next(
        b
        for b in projective_measurement(state, (ancilla,), bases=("Z",), destructive=False)
        if b.outcome == (+1,)
    )
    assert branch.destructive is False
    assert branch.surviving_qubit_wires == (ancilla,)
    survivor = branch.normalized_state()
    assert survivor.num_qubits == 1
    # The oscillator marginal is unchanged by keeping the qubit.
    got = survivor.characteristic_many(PROBE_SET, normalize=False)
    want = ref.characteristic(ref.cat_state(alpha, "even"), PROBE_SET)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


# --------------------------------------------------------------------------
# Enumeration requires completeness; a single ket is postselection
# --------------------------------------------------------------------------


def test_projective_measurement_rejects_a_single_arbitrary_ket():
    """One ket is not an outcome-complete measurement."""

    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="postselect_qubits"):
        projective_measurement(state, (ancilla,), basis_kets=[[1.0, 0.0]])


def test_projective_measurement_rejects_a_non_orthonormal_basis():
    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="orthonormal"):
        projective_measurement(state, (ancilla,), basis_kets=[[1.0, 0.0], [1.0, 0.0]])


def test_projective_measurement_accepts_a_validated_complete_basis():
    alpha = 2.0
    state, ancilla, _, _ = _fig27_state(alpha)
    x_basis = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    branches = projective_measurement(state, (ancilla,), basis_kets=x_basis)
    assert len(branches) == 2
    assert sum(b.probability for b in branches) == pytest.approx(1.0, abs=PROBABILITY_TOL)
    got = branches[0].normalized_state().characteristic_many(PROBE_SET, normalize=False)
    want = ref.characteristic(ref.coherent_state(alpha), PROBE_SET)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


def test_projective_measurement_requires_exactly_one_basis_specification():
    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="exactly one"):
        projective_measurement(state, (ancilla,))
    with pytest.raises(ValueError, match="exactly one"):
        projective_measurement(
            state, (ancilla,), bases=("Z",), basis_kets=np.eye(2, dtype=complex)
        )


def test_outcomes_may_restrict_an_enumerated_basis_and_is_recorded():
    state, ancilla, _, _ = _fig27_state(2.0)
    branches = projective_measurement(state, (ancilla,), bases=("X",), outcomes=[(+1,)])
    assert len(branches) == 1
    assert branches[0].outcome == (+1,)
    assert branches[0].diagnostics["outcome_complete"] is False


def test_outcomes_reject_bit_values_and_unknown_strings():
    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="eigenvalues"):
        projective_measurement(state, (ancilla,), bases=("X",), outcomes=[(0,)])


# --------------------------------------------------------------------------
# Postselection surface
# --------------------------------------------------------------------------


def test_postselect_accepts_an_arbitrary_normalized_ket():
    alpha = 2.0
    state, ancilla, _, _ = _fig27_state(alpha)
    branch = postselect_qubits(state, (ancilla,), ket=[1.0, 0.0])
    assert branch.diagnostics["outcome_complete"] is False
    assert branch.probability == pytest.approx(
        (1.0 + math.exp(-2.0 * alpha**2)) / 2.0, abs=PROBABILITY_TOL
    )


def test_postselect_matches_the_equivalent_pauli_branch():
    alpha = 1.4
    state, ancilla, _, _ = _fig27_state(alpha)
    by_ket = postselect_qubits(state, (ancilla,), ket=np.array([1, 1]) / math.sqrt(2))
    by_pauli = postselect_qubits(state, (ancilla,), bases=("X",), outcomes=(+1,))
    assert by_ket.probability == pytest.approx(by_pauli.probability, abs=PROBABILITY_TOL)


def test_postselect_rejects_an_unnormalized_ket():
    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="normalized"):
        postselect_qubits(state, (ancilla,), ket=[1.0, 1.0])


def test_postselect_rejects_conflicting_arguments():
    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="not both"):
        postselect_qubits(state, (ancilla,), bases=("Z",), outcomes=(+1,), ket=[1.0, 0.0])


# --------------------------------------------------------------------------
# Zero probability and fail-closed behaviour
# --------------------------------------------------------------------------


def test_zero_probability_branch_has_no_normalized_state():
    """A vacuum ancilla measured in Z can never yield ``-1``."""

    oscillator = mode("osc")
    ancilla = qubit("anc")
    state = SparseThetaKet.vacuum(1, (oscillator,), qubit_wires=(ancilla,))
    branch = next(
        b for b in projective_measurement(state, (ancilla,), bases=("Z",)) if b.outcome == (-1,)
    )
    assert branch.probability == 0.0
    assert branch.subnormalized_state is None
    assert not branch.is_supported
    with pytest.raises(ZeroDivisionError, match="no normalized conditional state"):
        branch.normalized_state()


def test_measurement_rejects_mistyped_or_duplicate_targets():
    state, ancilla, _, oscillator = _fig27_state(2.0)
    with pytest.raises(ValueError, match="qubit wires"):
        projective_measurement(state, (oscillator,), bases=("Z",))
    with pytest.raises(ValueError, match="distinct"):
        projective_measurement(state, (ancilla, ancilla), bases=("Z", "Z"))
    with pytest.raises(ValueError, match="one entry per target"):
        projective_measurement(state, (ancilla,), bases=("Z", "Z"))


def test_measurement_rejects_an_unknown_basis_letter():
    state, ancilla, _, _ = _fig27_state(2.0)
    with pytest.raises(ValueError, match="basis must be one of"):
        projective_measurement(state, (ancilla,), bases=("Q",))


def test_branch_reports_measured_and_surviving_wires():
    state, ancilla, _, oscillator = _fig27_state(2.0)
    branch = _branch(state, ancilla, "Z", +1)
    assert branch.measured_wires == (ancilla,)
    assert branch.surviving_qubit_wires == ()
    assert branch.surviving_mode_wires == (oscillator,)
    assert branch.diagnostics["subnormalized_norm"] == pytest.approx(
        math.sqrt(branch.probability), abs=1e-12
    )
