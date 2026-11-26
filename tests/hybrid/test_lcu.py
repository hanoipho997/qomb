"""Generic LCU over the phase-space ISA (LP1).

Gates (from the LCU/QSP handoff):

* LCU postselected characteristic max abs error on ``B`` ``<= 2e-10``;
* LCU postselection probability abs error ``<= 2e-12``;
* the ``m=1`` case reproduces Figure 27's probabilities ``<= 2e-12``.

The oracle is ``referees.cat_wigner.CoherentSuperposition``, which is exact for
LCU-of-displacements on **coherent** input.  It is deliberately *not* used for
squeezed input; that case is cross-checked against the independently built
Bohnmann Figure 2 round instead.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    HybridCircuit,
    HybridProgram,
    SparseThetaKet,
    hadamard,
    mode,
    qubit,
)
from qomb.hybrid.algorithms.lcu import (
    DisplacementLCU,
    LCUTerm,
    build_lcu_circuit,
    build_prepare,
    build_select,
    build_unprepare,
    run_lcu,
)
from qomb.hybrid.backends.theta_reference import ThetaReferenceBackend
from qomb.hybrid.measurements import postselect_qubits
from qomb.hybrid.papers.liu2026_fig27 import ADOPTED_ALPHA, probe_set
from qomb.hybrid.referees import cat_wigner as ref
from qomb.hybrid.states.sparse_theta import ThetaComponent, ThetaSuperposition
from qomb.state import GKPThetaState

PROBES = probe_set()
CHARACTERISTIC_TOL = 2e-10
PROBABILITY_TOL = 2e-12

OSC = mode("osc")


def _ancillas(spec: DisplacementLCU) -> tuple:
    return tuple(qubit(f"a{i}") for i in range(spec.num_ancillas))


def _coherent_reference(alpha: complex) -> ThetaSuperposition:
    """Return ``D(alpha)|vac>`` as a theta superposition with coefficient one."""

    state = GKPThetaState.vacuum(1)
    root_two = math.sqrt(2.0)
    state.displace(np.array([root_two * complex(alpha).real, root_two * complex(alpha).imag]))
    return ThetaSuperposition((ThetaComponent(1.0 + 0.0j, state),))


GENERIC_COMPLEX_4 = [
    (0.4, 0.8 + 0.3j),
    (1.2, -0.5 + 0.9j),
    (0.7, 1.1 - 0.4j),
    (2.0, -0.2 - 1.3j),
]


# --------------------------------------------------------------------------
# Package surface
# --------------------------------------------------------------------------


def test_algorithms_subpackage_is_importable_and_complete():
    """``algorithms`` follows the ``papers``/``referees`` precedent.

    It is imported as a subpackage rather than re-exported from the lightweight
    ``qomb.hybrid`` facade, because it pulls in ``backends`` and
    ``referees``.
    """

    import importlib

    module = importlib.import_module("qomb.hybrid.algorithms")
    for name in (
        "DisplacementLCU",
        "LCUTerm",
        "LCUResult",
        "run_lcu",
        "build_lcu_circuit",
        "build_prepare",
        "build_select",
        "build_unprepare",
        "AbelianQSP",
        "QSPResult",
        "run_qsp",
        "build_qsp_circuit",
    ):
        assert hasattr(module, name), f"{name} missing from qomb.hybrid.algorithms"
        assert name in module.__all__


# --------------------------------------------------------------------------
# Spec algebra
# --------------------------------------------------------------------------


def test_term_rejects_nonpositive_or_nonfinite_coefficients():
    with pytest.raises(ValueError, match="positive and finite"):
        LCUTerm(0.0, 1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        LCUTerm(-1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        LCUTerm(1.0, complex(np.inf, 0.0))


def test_spec_rejects_an_empty_term_list():
    with pytest.raises(ValueError, match="at least one term"):
        DisplacementLCU(())


@pytest.mark.parametrize(
    "count,ancillas", [(1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4)]
)
def test_ancilla_count_is_ceil_log2(count, ancillas):
    spec = DisplacementLCU.uniform([0.1 * (k + 1) for k in range(count)])
    assert spec.num_ancillas == ancillas
    assert spec.padded_size == 1 << ancillas


def test_normalization_is_the_coefficient_sum():
    spec = DisplacementLCU.from_pairs([(1.0, 0.5), (3.0, -0.5)])
    assert spec.normalization == pytest.approx(4.0)
    np.testing.assert_allclose(spec.padded_coefficients(), [1.0, 3.0], atol=0)


def test_padding_carries_zero_weight():
    """Padded branches must never contribute to ``A``."""

    spec = DisplacementLCU.from_pairs([(1.0, 0.9), (2.0, -0.6), (0.5, 0.2)])
    coefficients = spec.padded_coefficients()
    assert coefficients.size == 4
    assert coefficients[3] == 0.0
    assert spec.prepare_amplitudes()[3] == 0.0


# --------------------------------------------------------------------------
# PREPARE
# --------------------------------------------------------------------------


def test_prepare_is_unitary_and_has_the_right_first_column():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    matrix = spec.prepare_matrix()
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-14)
    np.testing.assert_allclose(matrix[:, 0], spec.prepare_amplitudes(), atol=1e-14)
    assert np.sum(spec.prepare_amplitudes() ** 2) == pytest.approx(1.0)


def test_m1_uniform_prepare_is_exactly_the_hadamard():
    """Figure 27's circuit is not merely reproduced numerically, but structurally."""

    spec = DisplacementLCU.uniform([ADOPTED_ALPHA, -ADOPTED_ALPHA])
    np.testing.assert_allclose(
        spec.prepare_matrix(), hadamard(qubit("a0")).matrix, atol=1e-14
    )


def test_unprepare_is_the_adjoint_of_prepare():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    ancillas = _ancillas(spec)
    prepare = build_prepare(spec, ancillas).matrix
    unprepare = build_unprepare(spec, ancillas).matrix
    np.testing.assert_allclose(unprepare, prepare.conj().T, atol=0)
    np.testing.assert_allclose(unprepare @ prepare, np.eye(4), atol=1e-14)


def test_prepare_rejects_a_wrong_ancilla_count():
    spec = DisplacementLCU.uniform([1.0, -1.0, 2.0, -2.0])
    with pytest.raises(ValueError, match="needs 2 ancillas"):
        build_prepare(spec, (qubit("a0"),))


# --------------------------------------------------------------------------
# Walsh expansion of SELECT
# --------------------------------------------------------------------------


def test_walsh_expansion_reconstructs_every_alpha():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    alphas = spec.padded_alphas()
    m = spec.num_ancillas
    for j in range(1 << m):
        total = sum(
            (-c if bin(mask & j).count("1") & 1 else c) for mask, c in spec.walsh_terms()
        )
        assert total == pytest.approx(alphas[j], abs=1e-14)


def test_linear_alpha_needs_only_singletons_and_a_constant():
    """An ``alpha_j`` linear in the bits of ``j`` must not cost ``2^m`` factors."""

    # alpha_j = base + sum_i j_i * step_i  ->  Walsh support = constant + singletons.
    base, steps = 0.3 + 0.1j, (0.7, -0.4j)
    alphas = []
    for j in range(4):
        bits = ((j >> 1) & 1, j & 1)
        alphas.append(base + sum(b * s for b, s in zip(bits, steps)))
    spec = DisplacementLCU.uniform(alphas)
    masks = {mask for mask, _ in spec.walsh_terms()}
    assert masks <= {0b00, 0b01, 0b10}
    assert 0b11 not in masks  # no quadratic term


def test_antisymmetric_m1_select_collapses_to_a_single_conditional_displacement():
    """``A = c(D(+a) + D(-a))`` needs exactly one Walsh factor: ``CD(a)``."""

    spec = DisplacementLCU.uniform([1.3, -1.3])
    assert len(spec.walsh_terms()) == 1
    operations = build_select(spec, _ancillas(spec), OSC)
    assert len(operations) == 1  # no phase correction either


@pytest.mark.parametrize("pairs", [[(1.0, 1.5), (3.0, -0.5)], [(1.0, 1.0), (1.0, -1.0), (1.0, 2.0), (1.0, -2.0)]])
def test_collinear_alphas_need_no_phase_correction(pairs):
    """All ``Im(c_S c_T^*)`` vanish when the Walsh coefficients are collinear."""

    spec = DisplacementLCU.from_pairs(pairs)
    assert not spec.needs_phase_correction()
    np.testing.assert_allclose(spec.composition_phases(), 1.0, atol=1e-14)


def test_generic_complex_alphas_do_need_a_phase_correction():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    assert spec.needs_phase_correction()
    operations = build_select(spec, _ancillas(spec), OSC)
    assert type(operations[-1]).__name__ == "QubitUnitary"


# --------------------------------------------------------------------------
# SELECT acts as sum_j |j><j| tensor D(alpha_j), phase included
# --------------------------------------------------------------------------


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_select_applies_exactly_d_alpha_on_each_computational_branch(index):
    """Prepared in ``|j>``, SELECT must leave the oscillator in ``D(alpha_j)|vac>``.

    The overlap is taken against a directly displaced vacuum with coefficient
    one, so this checks the branch **phase** too, not just the displacement.
    """

    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    ancillas = _ancillas(spec)
    state = SparseThetaKet(
        spec.num_ancillas,
        (OSC,),
        {index: ThetaSuperposition((ThetaComponent(1.0, GKPThetaState.vacuum(1)),))},
        qubit_wires=ancillas,
    )
    circuit = HybridCircuit(
        wires=ancillas + (OSC,), operations=build_select(spec, ancillas, OSC)
    )
    out = ThetaReferenceBackend().execute_from_state(
        HybridProgram(circuit=circuit), state
    ).final_state

    assert set(out.branches) == {index}
    expected = _coherent_reference(spec.padded_alphas()[index])
    overlap = out.branches[index].matrix_element(expected)
    assert overlap.real == pytest.approx(1.0, abs=1e-10)
    assert abs(overlap.imag) < 1e-10


def test_select_leaves_the_ancillas_alone():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    ancillas = _ancillas(spec)
    for operation in build_select(spec, ancillas, OSC):
        assert set(operation.wires) <= set(ancillas + (OSC,))


# --------------------------------------------------------------------------
# The LCU contract on vacuum, against the analytic oracle
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,pairs",
    [
        ("single term", [(2.5, 0.7 - 0.3j)]),
        ("m=1 uniform", [(1.0, 2.0), (1.0, -2.0)]),
        ("m=1 nonuniform", [(1.0, 1.5), (3.0, -0.5)]),
        ("m=2 collinear", [(1.0, 1.0), (1.0, -1.0), (1.0, 2.0), (1.0, -2.0)]),
        ("m=2 generic complex", GENERIC_COMPLEX_4),
        ("L=3 padded", [(1.0, 0.9), (2.0, -0.6 + 0.4j), (0.5, 0.2 - 1.1j)]),
        ("L=5 padded", [(1.0, 0.4), (2.0, -0.7j), (0.5, 1.1), (1.5, -0.3 + 0.8j), (0.8, 0.6 - 0.2j)]),
    ],
)
def test_postselected_state_is_a_over_s_on_vacuum(name, pairs):
    """``(<0^m| tensor I) UNPREPARE SELECT PREPARE |0^m, vac> = A|vac>/s``."""

    spec = DisplacementLCU.from_pairs(pairs)
    result = run_lcu(spec, _ancillas(spec), OSC)

    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(spec.analytic_operator_output().normalized(), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL

    assert result.success_probability == pytest.approx(
        spec.analytic_success_probability(), abs=PROBABILITY_TOL
    )


@pytest.mark.parametrize("pairs", [GENERIC_COMPLEX_4, [(1.0, 2.0), (1.0, -2.0)]])
def test_postselected_branch_carries_exactly_one_component_per_term(pairs):
    """``A|vac>/s`` has ``L`` terms, so ``L`` coherent components is optimal."""

    spec = DisplacementLCU.from_pairs(pairs)
    result = run_lcu(spec, _ancillas(spec), OSC)
    assert result.diagnostics()["coherent_components"] == spec.num_terms
    assert result.diagnostics()["cross_terms_preserved"] is True


def test_phase_correction_is_load_bearing():
    """Dropping the correction must visibly break the contract.

    Guards against a vacuously-passing test: if the composition phase did not
    matter, the correction could be silently wrong.
    """

    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    ancillas = _ancillas(spec)
    operations = build_select(spec, ancillas, OSC)
    want = ref.characteristic(spec.analytic_operator_output().normalized(), PROBES)

    def characteristic_with(select_operations):
        circuit = HybridCircuit(
            wires=ancillas + (OSC,),
            operations=(build_prepare(spec, ancillas),)
            + tuple(select_operations)
            + (build_unprepare(spec, ancillas),),
        )
        state = ThetaReferenceBackend().execute(HybridProgram(circuit=circuit)).final_state
        branch = postselect_qubits(
            state, ancillas, bases=("Z",) * len(ancillas), outcomes=(+1,) * len(ancillas)
        )
        return branch.normalized_state().characteristic_many(PROBES, normalize=False)

    assert np.max(np.abs(characteristic_with(operations) - want)) < CHARACTERISTIC_TOL
    # operations[-1] is the diagonal correction.
    assert np.max(np.abs(characteristic_with(operations[:-1]) - want)) > 1e-3


def test_lcu_on_a_coherent_input_matches_the_displaced_oracle():
    """The oracle covers coherent input, not just vacuum."""

    alpha_in = 0.6 - 0.35j
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    ancillas = _ancillas(spec)
    initial = SparseThetaKet(
        spec.num_ancillas,
        (OSC,),
        {0: _coherent_reference(alpha_in)},
        qubit_wires=ancillas,
    )
    result = run_lcu(spec, ancillas, OSC, initial=initial)
    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(spec.analytic_operator_output(alpha_in).normalized(), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL
    assert result.success_probability == pytest.approx(
        spec.analytic_success_probability(alpha_in), abs=PROBABILITY_TOL
    )


# --------------------------------------------------------------------------
# Figure 27 is the m=1 uniform LCU
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1.2, 1.4, 2.0])
def test_m1_uniform_lcu_reproduces_figure27(alpha):
    """``A = (D(+a)+D(-a))/2`` on vacuum gives the even cat with Figure 27's weight."""

    spec = DisplacementLCU.uniform([alpha, -alpha])
    result = run_lcu(spec, _ancillas(spec), OSC)

    assert result.success_probability == pytest.approx(
        (1.0 + math.exp(-2.0 * alpha**2)) / 2.0, abs=PROBABILITY_TOL
    )
    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(ref.cat_state(alpha, "even"), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


def test_m1_uniform_lcu_circuit_is_hadamard_cd_hadamard():
    """Structurally, not just numerically: the generic builder *is* Figure 27."""

    spec = DisplacementLCU.uniform([ADOPTED_ALPHA, -ADOPTED_ALPHA])
    circuit = build_lcu_circuit(spec, _ancillas(spec), OSC)
    assert [type(op).__name__ for op in circuit.operations] == [
        "QubitUnitary",
        "ZControlledGaussian",
        "QubitUnitary",
    ]
    conditional = circuit.operations[1]
    root_two = math.sqrt(2.0)
    np.testing.assert_allclose(
        conditional.plus.displacement, [root_two * ADOPTED_ALPHA, 0.0], atol=1e-14
    )
    np.testing.assert_allclose(
        conditional.minus.displacement, [-root_two * ADOPTED_ALPHA, 0.0], atol=1e-14
    )


# --------------------------------------------------------------------------
# Cross-check against the independently built Bohnmann Figure 2 round
# --------------------------------------------------------------------------


def test_generic_lcu_reproduces_the_bohnmann_round_on_squeezed_input():
    """Bohnmann Figure 2 is the same ``m=1`` LCU, on a squeezed vacuum.

    The analytic coherent oracle does **not** cover squeezed input, so the
    reference here is the independently written paper module.
    """

    from qomb.hybrid.papers import bohnmann2025 as paper

    initial = paper.initial_state()
    theirs = paper.postselected_gkp_round(initial)

    split = paper.split_label_repo()
    spec = DisplacementLCU.uniform([split, -split])
    mine = run_lcu(spec, (paper.ANCILLA,), paper.OSCILLATOR, initial=initial, destructive=False)

    assert mine.success_probability == pytest.approx(
        theirs.conditional_probability, abs=PROBABILITY_TOL
    )
    probes = paper.probe_betas()
    got = mine.accepted_state.characteristic_many(probes, normalize=False)
    want = theirs.accepted_state.characteristic_many(probes, normalize=False)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


# --------------------------------------------------------------------------
# Ancilla handling
# --------------------------------------------------------------------------


def test_nondestructive_run_restores_the_ancillas_to_zero():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    ancillas = _ancillas(spec)
    result = run_lcu(spec, ancillas, OSC, destructive=False)
    assert result.accepted_state.num_qubits == spec.num_ancillas
    probabilities = result.accepted_state.qubit_probabilities(ancillas)
    expected = np.zeros(4)
    expected[0] = 1.0
    np.testing.assert_allclose(probabilities, expected, atol=1e-10)


def test_destructive_run_removes_the_ancillas():
    spec = DisplacementLCU.from_pairs(GENERIC_COMPLEX_4)
    result = run_lcu(spec, _ancillas(spec), OSC, destructive=True)
    assert result.accepted_state.num_qubits == 0


def test_run_rejects_a_mode_as_ancilla():
    spec = DisplacementLCU.uniform([1.0, -1.0])
    with pytest.raises(ValueError, match="qubit wires"):
        run_lcu(spec, (mode("bad"),), OSC)


def test_select_rejects_a_qubit_as_oscillator():
    spec = DisplacementLCU.uniform([1.0, -1.0])
    with pytest.raises(ValueError, match="must be a mode"):
        build_select(spec, _ancillas(spec), qubit("nope"))


# --------------------------------------------------------------------------
# Coalescing
# --------------------------------------------------------------------------


def test_repeated_alphas_coalesce_exactly():
    """Two LCU terms with the same alpha denote one Gaussian endpoint."""

    spec = DisplacementLCU.from_pairs([(1.0, 0.5), (2.0, 0.5), (1.0, -0.5)])
    result = run_lcu(spec, _ancillas(spec), OSC)
    before = result.diagnostics()["coherent_components"]
    compact = result.accepted_state.copy().coalesce_exact_gaussian_components()
    after = sum(len(s.components) for s in compact.branches.values())
    assert before == 3
    assert after == 2  # 0.5 appears twice
    # Coalescing is an algebraic identity: observables must not move.
    np.testing.assert_allclose(
        compact.characteristic_many(PROBES, normalize=False),
        result.accepted_state.characteristic_many(PROBES, normalize=False),
        atol=1e-12,
    )
