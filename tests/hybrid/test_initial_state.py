"""Typed finite-energy initial-state injection (WP5).

``ThetaReferenceBackend.execute`` starts from vacuum.  Figure 27 passes without
this path, but the result is not a *qubit-GKP* simulator API until an existing
finite-energy ``GKPThetaState`` can be injected and driven by the phase-space
ISA.  These tests exercise ``CD``, a qubit rotation, and a two-mode beam
splitter on finite-energy GKP input.
"""

from __future__ import annotations

import numpy as np
import pytest

from qomb.hybrid import (
    ExecutionPolicy,
    HybridCircuit,
    HybridProgram,
    SparseThetaKet,
    beamsplitter,
    displacement,
    hadamard,
    mode,
    qubit,
    qubit_rotation,
    z_conditioned_displacement,
)
from qomb.hybrid.backends.theta_reference import ThetaReferenceBackend
from qomb.hybrid.measurements import projective_measurement
from qomb.state import GKPThetaState

# A finite-energy (Fock-damped) qunaught: the repository's finite-energy
# GKP-family state.  kmax is kept small so the tests stay fast.
GKP_BETA = 0.3
GKP_KMAX = 2


def _gkp_state(num_modes: int = 1) -> GKPThetaState:
    if num_modes == 1:
        return GKPThetaState.qunaught(beta=GKP_BETA, kmax=GKP_KMAX)
    return GKPThetaState.product_qunaughts(num_modes, beta=GKP_BETA, kmax=GKP_KMAX)


PROBES = np.array([[0.0, 0.0], [0.3, -0.2], [-0.7, 0.5], [1.0, 1.0]], dtype=float)


# --------------------------------------------------------------------------
# SparseThetaKet.from_theta_state
# --------------------------------------------------------------------------


def test_from_theta_state_wraps_a_finite_energy_state():
    oscillator = mode("osc")
    ancilla = qubit("anc")
    theta = _gkp_state()
    ket = SparseThetaKet.from_theta_state(
        theta, num_qubits=1, modes=(oscillator,), qubit_wires=(ancilla,)
    )
    assert ket.num_qubits == 1
    assert ket.modes == (oscillator,)
    assert set(ket.branches) == {0}
    # The joint characteristic must equal the bare oscillator's.
    got = ket.characteristic_many(PROBES, normalize=True)
    want = np.array(
        [theta.characteristic(beta, normalize=True) for beta in PROBES], dtype=complex
    )
    np.testing.assert_allclose(got, want, atol=1e-10)


def test_from_theta_state_normalizes_an_unnormalized_descriptor():
    """Pure-comb descriptors carry an arbitrary scale and are not normalized.

    ``qunaught`` has norm != 1, so injecting it verbatim would make branch
    weights fail to sum to one.  Injection normalizes by default.
    """

    oscillator = mode("osc")
    theta = _gkp_state()
    raw = SparseThetaKet.from_theta_state(
        theta, num_qubits=0, modes=(oscillator,), qubit_wires=(), normalize=False
    )
    assert raw.norm() != pytest.approx(1.0, abs=1e-3)

    normalized = SparseThetaKet.from_theta_state(
        theta, num_qubits=0, modes=(oscillator,), qubit_wires=()
    )
    assert normalized.norm() == pytest.approx(1.0, abs=1e-10)
    # Normalizing changes only the scale, not the physical state.
    np.testing.assert_allclose(
        normalized.characteristic_many(PROBES, normalize=True),
        raw.characteristic_many(PROBES, normalize=True),
        atol=1e-10,
    )


def test_from_theta_state_copies_transactionally():
    """The caller's state must be neither mutated nor aliased."""

    oscillator = mode("osc")
    theta = _gkp_state()
    before = np.array([theta.characteristic(beta, normalize=True) for beta in PROBES])
    ket = SparseThetaKet.from_theta_state(theta, num_qubits=0, modes=(oscillator,), qubit_wires=())

    # Mutating the injected copy must not disturb the original.
    ket.apply_affine_gaussian(displacement(oscillator, 1.0, 0.5))
    after = np.array([theta.characteristic(beta, normalize=True) for beta in PROBES])
    np.testing.assert_allclose(before, after, atol=0.0)


def test_from_theta_state_can_target_a_nonzero_bitstring():
    oscillator = mode("osc")
    wires = (qubit("a"), qubit("b"))
    ket = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=2, modes=(oscillator,), qubit_wires=wires, bitstring=0b10
    )
    assert set(ket.branches) == {0b10}
    probabilities = ket.qubit_probabilities(wires)
    np.testing.assert_allclose(probabilities, [0.0, 0.0, 1.0, 0.0], atol=1e-12)


def test_from_theta_state_validates_dimensions_and_types():
    oscillator = mode("osc")
    with pytest.raises(TypeError, match="GKPThetaState"):
        SparseThetaKet.from_theta_state(object(), num_qubits=0, modes=(oscillator,))
    with pytest.raises(ValueError, match="modes"):
        SparseThetaKet.from_theta_state(
            _gkp_state(1), num_qubits=0, modes=(oscillator, mode("b"))
        )
    with pytest.raises(ValueError, match="bitstring"):
        SparseThetaKet.from_theta_state(
            _gkp_state(), num_qubits=1, modes=(oscillator,), bitstring=4
        )
    with pytest.raises(ValueError, match="nonnegative"):
        SparseThetaKet.from_theta_state(_gkp_state(), num_qubits=-1, modes=(oscillator,))


# --------------------------------------------------------------------------
# ThetaReferenceBackend.execute_from_state
# --------------------------------------------------------------------------


def test_execute_keeps_its_vacuum_default():
    oscillator = mode("osc")
    ancilla = qubit("anc")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(ancilla, oscillator), operations=(hadamard(ancilla),)
        )
    )
    result = ThetaReferenceBackend().execute(program)
    assert result.certificate["initial_state"] == "vacuum"


def test_execute_from_state_runs_cd_on_finite_energy_gkp_input():
    """``CD`` on a finite-energy GKP mode: exact, normalized, correct branches."""

    oscillator = mode("osc")
    ancilla = qubit("anc")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(ancilla, oscillator),
            operations=(
                hadamard(ancilla),
                z_conditioned_displacement(ancilla, oscillator, 0.4 + 0.2j),
                hadamard(ancilla),
            ),
        )
    )
    initial = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=1, modes=(oscillator,), qubit_wires=(ancilla,)
    )
    result = ThetaReferenceBackend().execute_from_state(program, initial)

    assert result.certificate["initial_state"] == "injected"
    assert result.certificate["guarantee"] == "exact"
    assert result.certificate["guarantee_scope"] == "operations"
    state = result.final_state
    # The circuit is unitary, so it preserves the injected unit norm.
    assert state.norm() == pytest.approx(1.0, abs=1e-9)

    branches = projective_measurement(state, (ancilla,), bases=("Z",))
    assert sum(b.probability for b in branches) == pytest.approx(1.0, abs=1e-9)
    # CD entangles the ancilla with the GKP mode, so Z is no longer certain.
    assert all(0.0 < b.probability < 1.0 for b in branches)


def test_execute_from_state_does_not_mutate_the_caller_state():
    oscillator = mode("osc")
    ancilla = qubit("anc")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(ancilla, oscillator),
            operations=(
                hadamard(ancilla),
                z_conditioned_displacement(ancilla, oscillator, 1.0),
            ),
        )
    )
    initial = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=1, modes=(oscillator,), qubit_wires=(ancilla,)
    )
    before = initial.characteristic_many(PROBES, normalize=True)
    backend = ThetaReferenceBackend()
    backend.execute_from_state(program, initial)
    after = initial.characteristic_many(PROBES, normalize=True)
    np.testing.assert_allclose(before, after, atol=0.0)
    assert set(initial.branches) == {0}


def test_execute_from_state_runs_a_qubit_rotation_on_gkp_input():
    oscillator = mode("osc")
    ancilla = qubit("anc")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(ancilla, oscillator),
            operations=(qubit_rotation(ancilla, np.pi / 2, 0.0),),
        )
    )
    initial = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=1, modes=(oscillator,), qubit_wires=(ancilla,)
    )
    result = ThetaReferenceBackend().execute_from_state(program, initial)
    # R_0(pi/2) on |0> gives an equal-weight superposition.
    np.testing.assert_allclose(
        result.final_state.qubit_probabilities((ancilla,)), [0.5, 0.5], atol=1e-10
    )
    assert result.final_state.norm() == pytest.approx(1.0, abs=1e-9)


def test_execute_from_state_runs_a_two_mode_beamsplitter_on_gkp_input():
    """A beam splitter on two finite-energy GKP modes must preserve the norm."""

    a, b = mode("a"), mode("b")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(a, b), operations=(beamsplitter(a, b, np.pi / 2, np.pi / 2),)
        )
    )
    initial = SparseThetaKet.from_theta_state(
        _gkp_state(2), num_qubits=0, modes=(a, b), qubit_wires=()
    )
    result = ThetaReferenceBackend().execute_from_state(program, initial)
    state = result.final_state
    assert state.num_modes == 2
    # chi(0) normalizes to one; the beam splitter is unitary.
    value = state.characteristic(np.zeros(4), normalize=True)
    assert value.real == pytest.approx(1.0, abs=1e-9)


def test_execute_from_state_validates_wire_order():
    a, b = mode("a"), mode("b")
    program = HybridProgram(
        circuit=HybridCircuit(wires=(a, b), operations=(beamsplitter(a, b, 0.3, 0.0),))
    )
    # Modes supplied in the wrong order.
    swapped = SparseThetaKet.from_theta_state(
        _gkp_state(2), num_qubits=0, modes=(b, a), qubit_wires=()
    )
    with pytest.raises(ValueError, match="mode wires must match"):
        ThetaReferenceBackend().execute_from_state(program, swapped)


def test_execute_from_state_validates_qubit_count_and_order():
    oscillator = mode("osc")
    first, second = qubit("q0"), qubit("q1")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(first, second, oscillator), operations=(hadamard(first),)
        )
    )
    too_few = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=1, modes=(oscillator,), qubit_wires=(first,)
    )
    with pytest.raises(ValueError, match="qubits but the circuit declares"):
        ThetaReferenceBackend().execute_from_state(program, too_few)

    wrong_order = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=2, modes=(oscillator,), qubit_wires=(second, first)
    )
    with pytest.raises(ValueError, match="qubit wires must match"):
        ThetaReferenceBackend().execute_from_state(program, wrong_order)


def test_execute_from_state_rejects_a_non_state_argument():
    oscillator = mode("osc")
    program = HybridProgram(
        circuit=HybridCircuit(wires=(oscillator,), operations=())
    )
    with pytest.raises(TypeError, match="SparseThetaKet"):
        ThetaReferenceBackend().execute_from_state(program, object())


def test_execute_from_state_still_honours_capability_analysis():
    """Injection must not bypass the fail-closed capability report."""

    from qomb.hybrid import OpaqueOperation, UnsupportedProgramError

    oscillator = mode("osc")
    program = HybridProgram(
        circuit=HybridCircuit(
            wires=(oscillator,),
            operations=(OpaqueOperation("kerr", (oscillator,)),),
        )
    )
    initial = SparseThetaKet.from_theta_state(
        _gkp_state(), num_qubits=0, modes=(oscillator,), qubit_wires=()
    )
    with pytest.raises(UnsupportedProgramError):
        ThetaReferenceBackend().execute_from_state(program, initial, ExecutionPolicy())
