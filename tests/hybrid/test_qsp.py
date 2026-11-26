"""Abelian hybrid QSP over the phase-space ISA (LP2).

Gates (from the LCU/QSP handoff):

* conditional characteristic max abs error on ``B`` ``<= 2e-10``;
* the declared phase convention is locked by a test, not asserted in prose;
* a QSP identity (the parity constraint) is asserted, so the suite cannot pass
  vacuously.

The oracle is ``referees.cat_wigner.CoherentSuperposition``: on coherent input
the conditional state is a superposition of ``p``-displaced vacua.  It is
deliberately not used for squeezed input.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    SparseThetaKet,
    SparseThetaLimits,
    mode,
    qubit,
    z_conditioned_displacement,
    z_quadrature_coupling,
)
from qomb.hybrid.algorithms.qsp import (
    AbelianQSP,
    build_qsp_circuit,
    build_qsp_operations,
    outcome_ket,
    rotation_matrix,
    run_qsp,
)
from qomb.hybrid.papers.liu2026_fig27 import probe_set
from qomb.hybrid.referees import cat_wigner as ref
from qomb.hybrid.states.sparse_theta import ThetaComponent, ThetaSuperposition
from qomb.state import GKPThetaState

PROBES = probe_set()
CHARACTERISTIC_TOL = 2e-10
PROBABILITY_TOL = 2e-12

ANCILLA = qubit("anc")
OSC = mode("osc")

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

#: Exactly representable in binary (2t = 0.5), so exact coalescing is not
#: defeated by floating-point drift.
DYADIC_SIGNAL = 0.25

BIG_LIMITS = SparseThetaLimits(
    max_total_components=10**7,
    max_components_per_branch=10**7,
    max_pair_contractions=10**9,
    max_query_work_units=10**12,
)


def _schedule(degree: int, seed: int = 0) -> tuple[float, ...]:
    rng = np.random.default_rng(seed)
    return tuple(rng.uniform(-np.pi, np.pi, degree + 1))


def _coherent_state_ket(alpha: complex) -> ThetaSuperposition:
    state = GKPThetaState.vacuum(1)
    root_two = math.sqrt(2.0)
    state.displace(np.array([root_two * complex(alpha).real, root_two * complex(alpha).imag]))
    return ThetaSuperposition((ThetaComponent(1.0 + 0.0j, state),))


def _direct_unitary(spec: AbelianQSP, theta: float) -> np.ndarray:
    """Build ``U(theta)`` by direct matrix product, independent of the Laurent path."""

    matrix = rotation_matrix(spec.phases[0])
    signal = np.diag([np.exp(1.0j * theta), np.exp(-1.0j * theta)])
    for phase in spec.phases[1:]:
        matrix = rotation_matrix(phase) @ signal @ matrix
    return matrix


# --------------------------------------------------------------------------
# The declared convention
# --------------------------------------------------------------------------


def test_declared_convention_rotation_has_a_half_angle_and_the_signal_does_not():
    """The asymmetry is a real choice and is locked here.

    ``R(phi) = exp(-i (phi/2) X)`` carries a Bloch half-angle, so ``R(pi) = -iX``.
    ``S = exp(i t q Z)`` carries none, so its branch displaces ``p`` by ``t``.
    """

    # Rotation: half-angle.
    np.testing.assert_allclose(rotation_matrix(np.pi), -1.0j * PAULI_X, atol=1e-14)
    np.testing.assert_allclose(rotation_matrix(0.0), np.eye(2), atol=1e-14)
    for phi in (0.3, 1.7, -0.9):
        expected = math.cos(phi / 2) * np.eye(2) - 1.0j * math.sin(phi / 2) * PAULI_X
        np.testing.assert_allclose(rotation_matrix(phi), expected, atol=1e-14)

    # Signal: no half-angle -- the Z=+1 branch shifts p by the full +t.
    # At hbar=1, exp(i t q) p exp(-i t q) = p + t, so the shift is t, not 2t.
    spec = AbelianQSP((0.0, 0.0), 0.4)
    operations = build_qsp_operations(spec, ANCILLA, OSC)
    signal = operations[1]
    np.testing.assert_allclose(signal.plus.displacement, [0.0, 0.4], atol=1e-14)
    np.testing.assert_allclose(signal.minus.displacement, [0.0, -0.4], atol=1e-14)


def test_signal_is_the_pre_existing_quadrature_coupling_and_equals_cd_of_i_t():
    """``S == z_quadrature_coupling('q', t) == CD(i t/sqrt(2))``.

    Locks the QSP signal against two constructors that predate this module.
    The conditional-displacement form carries the coherent-label ``sqrt(2)``;
    the quadrature coupling takes the canonical coefficient directly.
    """

    t = 0.37
    spec = AbelianQSP((0.0, 0.0), t)
    signal = build_qsp_operations(spec, ANCILLA, OSC)[1]
    coupling = z_quadrature_coupling(ANCILLA, OSC, quadrature="q", coefficient=t)
    conditional = z_conditioned_displacement(ANCILLA, OSC, 1.0j * t / math.sqrt(2.0))
    for reference in (coupling, conditional):
        np.testing.assert_allclose(signal.plus.displacement, reference.plus.displacement, atol=1e-15)
        np.testing.assert_allclose(signal.minus.displacement, reference.minus.displacement, atol=1e-15)


def test_signal_alpha_is_i_times_the_coefficient():
    """``alpha = i t/sqrt(2)``: the label that translates ``p`` by exactly ``t``."""

    spec = AbelianQSP((0.0, 0.0), 0.4)
    assert spec.signal_alpha == pytest.approx(0.4j / math.sqrt(2.0))


def test_circuit_order_is_rotation_signal_rotation():
    spec = AbelianQSP(_schedule(3), DYADIC_SIGNAL)
    circuit = build_qsp_circuit(spec, ANCILLA, OSC)
    assert [type(op).__name__ for op in circuit.operations] == [
        "QubitUnitary",
        "ZControlledGaussian",
        "QubitUnitary",
        "ZControlledGaussian",
        "QubitUnitary",
        "ZControlledGaussian",
        "QubitUnitary",
    ]
    assert spec.degree == 3
    assert len(circuit.operations) == 2 * spec.degree + 1


# --------------------------------------------------------------------------
# Spec validation
# --------------------------------------------------------------------------


def test_spec_rejects_empty_or_nonfinite_input():
    with pytest.raises(ValueError, match="at least one phase"):
        AbelianQSP((), 0.25)
    with pytest.raises(ValueError, match="phases must be finite"):
        AbelianQSP((0.1, np.inf), 0.25)
    with pytest.raises(ValueError, match="signal coefficient must be finite"):
        AbelianQSP((0.1, 0.2), np.nan)


def test_builder_rejects_mistyped_wires():
    spec = AbelianQSP((0.1, 0.2), 0.25)
    with pytest.raises(ValueError, match="ancilla must be a qubit"):
        build_qsp_operations(spec, OSC, OSC)
    with pytest.raises(ValueError, match="must be a mode"):
        build_qsp_operations(spec, ANCILLA, ANCILLA)


# --------------------------------------------------------------------------
# The Laurent expansion
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5, 8])
def test_laurent_expansion_reproduces_the_direct_matrix_product(degree):
    """``sum_n M_n z^n`` must equal the plain product ``R S R ... S R``."""

    spec = AbelianQSP(_schedule(degree, seed=degree), DYADIC_SIGNAL)
    for theta in (0.0, 0.31, 1.27, -0.83):
        np.testing.assert_allclose(
            spec.qubit_unitary_at(theta), _direct_unitary(spec, theta), atol=1e-13
        )


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5, 8])
def test_qsp_unitary_is_unitary_for_every_real_signal_angle(degree):
    spec = AbelianQSP(_schedule(degree, seed=degree + 100), DYADIC_SIGNAL)
    for theta in (0.0, 0.7, -1.9, 2.6):
        matrix = spec.qubit_unitary_at(theta)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-13)


@pytest.mark.parametrize("degree", [1, 2, 3, 5, 8])
def test_parity_constraint(degree):
    """QSP identity: ``M_n = 0`` unless ``n = d (mod 2)``.

    ``n = sum_k z_k`` over ``d`` signs, so the parity is forced.  The support is
    also asserted non-trivial, so this cannot pass by everything being zero.
    """

    spec = AbelianQSP(_schedule(degree, seed=degree + 7), DYADIC_SIGNAL)
    support = sorted(spec.matrix_laurent())
    assert support, "the Laurent expansion must not be empty"
    assert all((n - degree) % 2 == 0 for n in support)
    assert max(abs(n) for n in support) <= degree
    # Non-vacuous: the extremal degrees are actually populated.
    assert degree in support and -degree in support


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5])
def test_laurent_degree_is_bounded_by_the_signal_count(degree):
    spec = AbelianQSP(_schedule(degree, seed=degree + 3), DYADIC_SIGNAL)
    assert all(abs(n) <= degree for n in spec.matrix_laurent())


def test_degree_zero_has_no_signal_and_a_constant_polynomial():
    spec = AbelianQSP((0.9,), DYADIC_SIGNAL)
    assert spec.degree == 0
    assert sorted(spec.matrix_laurent()) == [0]
    operations = build_qsp_operations(spec, ANCILLA, OSC)
    assert len(operations) == 1
    assert type(operations[0]).__name__ == "QubitUnitary"


def test_laurent_coefficients_reject_a_malformed_ket():
    spec = AbelianQSP((0.1, 0.2), DYADIC_SIGNAL)
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        spec.laurent_coefficients([1.0, 0.0, 0.0])


# --------------------------------------------------------------------------
# The known two-term case: d=1 with phi=(pi/2, pi/2) encodes sin and cos
# --------------------------------------------------------------------------


def test_d1_half_pi_schedule_block_encodes_sine_and_cosine():
    """``<0|U|0> = i sin(theta)`` and ``<1|U|0> = -i cos(theta)``.

    Derived by hand: ``R(pi/2) diag(z,1/z) R(pi/2)`` has ``(0,0)`` entry
    ``(z - 1/z)/2``.
    """

    spec = AbelianQSP((np.pi / 2, np.pi / 2), DYADIC_SIGNAL)

    zero = spec.laurent_coefficients(outcome_ket("Z", +1))
    assert zero[+1] == pytest.approx(0.5, abs=1e-14)
    assert zero[-1] == pytest.approx(-0.5, abs=1e-14)

    one = spec.laurent_coefficients(outcome_ket("Z", -1))
    assert one[+1] == pytest.approx(-0.5j, abs=1e-14)
    assert one[-1] == pytest.approx(-0.5j, abs=1e-14)

    for theta in (0.0, 0.4, -1.1, 2.2):
        matrix = spec.qubit_unitary_at(theta)
        assert matrix[0, 0] == pytest.approx(1.0j * math.sin(theta), abs=1e-13)
        assert matrix[1, 0] == pytest.approx(-1.0j * math.cos(theta), abs=1e-13)


def test_sine_block_gives_the_odd_cat_on_vacuum():
    """``i sin(t q)|vac> ~ (D(a) - D(-a))|vac>``: the odd cat at ``a = i t/sqrt(2)``.

    Ties the QSP result back to the already-certified Figure 27 contract, with
    the source's own probability ``(1 - exp(-2|alpha|^2))/2``.
    """

    t = DYADIC_SIGNAL
    alpha = 1.0j * t / math.sqrt(2.0)
    spec = AbelianQSP((np.pi / 2, np.pi / 2), t)
    result = run_qsp(spec, ANCILLA, OSC, basis="Z", outcome=+1)

    assert result.success_probability == pytest.approx(
        (1.0 - math.exp(-2.0 * abs(alpha) ** 2)) / 2.0, abs=PROBABILITY_TOL
    )
    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(ref.cat_state(alpha, "odd"), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


def test_cosine_block_gives_the_even_cat_on_vacuum():
    t = DYADIC_SIGNAL
    alpha = 1.0j * t / math.sqrt(2.0)
    spec = AbelianQSP((np.pi / 2, np.pi / 2), t)
    result = run_qsp(spec, ANCILLA, OSC, basis="Z", outcome=-1)

    assert result.success_probability == pytest.approx(
        (1.0 + math.exp(-2.0 * abs(alpha) ** 2)) / 2.0, abs=PROBABILITY_TOL
    )
    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(ref.cat_state(alpha, "even"), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL


def test_the_two_z_outcomes_are_a_complete_measurement():
    spec = AbelianQSP(_schedule(4, seed=11), DYADIC_SIGNAL)
    total = sum(
        run_qsp(spec, ANCILLA, OSC, basis="Z", outcome=outcome).success_probability
        for outcome in (+1, -1)
    )
    assert total == pytest.approx(1.0, abs=PROBABILITY_TOL)


# --------------------------------------------------------------------------
# The conditional state against the analytic oracle
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4, 6])
@pytest.mark.parametrize("basis,outcome", [("Z", +1), ("Z", -1), ("X", +1)])
def test_conditional_state_matches_the_oracle_on_vacuum(degree, basis, outcome):
    spec = AbelianQSP(_schedule(degree, seed=degree + 21), DYADIC_SIGNAL)
    result = run_qsp(spec, ANCILLA, OSC, basis=basis, outcome=outcome)
    ket = outcome_ket(basis, outcome)

    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(spec.analytic_output(ket).normalized(), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL

    assert result.success_probability == pytest.approx(
        spec.analytic_success_probability(ket), abs=PROBABILITY_TOL
    )


@pytest.mark.parametrize("degree", [1, 3])
def test_conditional_state_matches_the_oracle_on_coherent_input(degree):
    """The oracle covers coherent input, not only vacuum."""

    alpha_in = 0.7 - 0.4j
    spec = AbelianQSP(_schedule(degree, seed=degree + 31), DYADIC_SIGNAL)
    initial = SparseThetaKet(
        1, (OSC,), {0: _coherent_state_ket(alpha_in)}, qubit_wires=(ANCILLA,)
    )
    result = run_qsp(spec, ANCILLA, OSC, initial=initial)
    ket = outcome_ket("Z", +1)

    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(spec.analytic_output(ket, alpha_in).normalized(), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL
    assert result.success_probability == pytest.approx(
        spec.analytic_success_probability(ket, alpha_in), abs=PROBABILITY_TOL
    )


def test_a_nonzero_signal_actually_displaces():
    """Guard: with ``t=0`` the oscillator must stay in vacuum.

    Ensures the oracle agreement above is not trivially satisfied by a
    do-nothing signal.
    """

    spec = AbelianQSP(_schedule(3, seed=5), 0.0)
    result = run_qsp(spec, ANCILLA, OSC)
    got = result.accepted_state.characteristic_many(PROBES, normalize=False)
    want = ref.characteristic(ref.coherent_state(0.0), PROBES)
    assert np.max(np.abs(got - want)) < CHARACTERISTIC_TOL

    moved = run_qsp(AbelianQSP(_schedule(3, seed=5), DYADIC_SIGNAL), ANCILLA, OSC)
    moved_chi = moved.accepted_state.characteristic_many(PROBES, normalize=False)
    assert np.max(np.abs(moved_chi - want)) > 1e-3


# --------------------------------------------------------------------------
# Component growth: linear in depth, not exponential
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 3, 5, 8, 12, 20, 40])
def test_component_count_is_linear_in_depth(degree):
    """Per-layer coalescing holds the state at ``O(d)`` for the whole sequence.

    ``n = sum_k z_k`` takes ``d+1`` values, so the ``2^d`` sign paths collapse
    onto the Laurent support.  This is the corrected growth claim: **linear in
    depth**, not ``2^d``.  A dyadic signal is used so exact-equality coalescing
    is not defeated by floating-point drift.

    Depth 40 is included deliberately: the raw path would need ``2^41``
    components there and is not merely slow but impossible, so this test would
    be unrunnable without per-layer coalescing.
    """

    spec = AbelianQSP(_schedule(degree, seed=degree + 41), DYADIC_SIGNAL)
    result = run_qsp(spec, ANCILLA, OSC)

    # d+1 endpoints per qubit branch, two branches.
    assert result.final_total_components == 2 * (degree + 1)
    # The peak never explodes: coalescing runs after every rotation.
    assert result.peak_total_components <= 4 * (degree + 1)

    components = result.branch.diagnostics["coherent_components"]
    assert components == degree + 1
    assert components == len(spec.laurent_coefficients(outcome_ket("Z", +1)))


@pytest.mark.parametrize("degree", [1, 2, 3, 5])
def test_coalescing_preserves_every_observable(degree):
    """Coalescing is an algebraic identity, so ``coalesce`` must not move numbers.

    Kept to moderate depth because the ``coalesce=False`` arm keeps every sign
    path and pays ``4^d`` contractions for its branch probability -- which is
    precisely why the default is ``True``.
    """

    spec = AbelianQSP(_schedule(degree, seed=degree + 41), DYADIC_SIGNAL)
    compact = run_qsp(spec, ANCILLA, OSC, coalesce=True)
    raw = run_qsp(spec, ANCILLA, OSC, coalesce=False)

    # Each rotation copies every component into both qubit branches.
    assert raw.final_total_components == 2 ** (degree + 1)
    assert compact.final_total_components == 2 * (degree + 1)
    assert compact.success_probability == pytest.approx(
        raw.success_probability, abs=1e-12
    )
    np.testing.assert_allclose(
        compact.accepted_state.characteristic_many(PROBES, normalize=False),
        raw.accepted_state.characteristic_many(PROBES, normalize=False),
        atol=1e-12,
    )


def test_the_raw_path_hits_the_resource_limit_where_coalescing_does_not():
    """The exponential intermediate is real, and the preflight catches it.

    Coalescing only at the *end* would not help: the pre-measurement state has
    already exceeded ``max_components_per_branch``.  This is why ``run_qsp``
    coalesces per layer rather than once.
    """

    from qomb.hybrid import SparseThetaResourceError

    spec = AbelianQSP(_schedule(12, seed=3), DYADIC_SIGNAL)
    with pytest.raises(SparseThetaResourceError):
        run_qsp(spec, ANCILLA, OSC, coalesce=False)
    # The same circuit is comfortable with per-layer coalescing.
    assert run_qsp(spec, ANCILLA, OSC, coalesce=True).final_total_components == 26


def test_non_dyadic_signal_inflates_the_coalesced_count():
    """Exact coalescing needs exact descriptor equality.

    ``0.6 - 0.3 = 0.29999999999999993``, so with a non-dyadic displacement some
    paths that should share an endpoint drift apart and fail to merge.  Growth
    stays linear; only the constant worsens.  Recorded so the dyadic choice in
    the benchmarks is a stated decision, not an accident.
    """

    degree = 8
    phases = _schedule(degree, seed=99)
    dyadic = run_qsp(AbelianQSP(phases, 0.25), ANCILLA, OSC)
    drifting = run_qsp(AbelianQSP(phases, 0.15), ANCILLA, OSC)

    assert dyadic.branch.diagnostics["coherent_components"] == degree + 1
    inflated = drifting.branch.diagnostics["coherent_components"]
    assert inflated > degree + 1
    assert inflated < 2**degree  # still far from exponential


# --------------------------------------------------------------------------
# Result surface
# --------------------------------------------------------------------------


def test_result_diagnostics_report_the_schedule_and_support():
    spec = AbelianQSP(_schedule(3, seed=13), DYADIC_SIGNAL)
    diagnostics = run_qsp(spec, ANCILLA, OSC).diagnostics()
    assert diagnostics["degree"] == 3
    assert diagnostics["signal_coefficient"] == DYADIC_SIGNAL
    assert diagnostics["basis"] == "Z"
    assert diagnostics["outcome"] == +1
    assert diagnostics["cross_terms_preserved"] is True
    assert diagnostics["laurent_support"] == [-3, -1, 1, 3]
    assert diagnostics["coalesced"] is True
    assert diagnostics["final_total_components"] == 2 * (3 + 1)


def test_destructive_and_nondestructive_runs():
    spec = AbelianQSP(_schedule(2, seed=17), DYADIC_SIGNAL)
    assert run_qsp(spec, ANCILLA, OSC, destructive=True).accepted_state.num_qubits == 0
    kept = run_qsp(spec, ANCILLA, OSC, destructive=False)
    assert kept.accepted_state.num_qubits == 1
    np.testing.assert_allclose(
        kept.accepted_state.qubit_probabilities((ANCILLA,)), [1.0, 0.0], atol=1e-10
    )
