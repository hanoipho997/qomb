"""Figure 2 of Bohnmann et al.: postselected coherent LCU preparation.

The mandatory gates are stated as module constants so a threshold cannot drift
silently between the test and the report driver.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid.observables.gkp import effective_gkp_squeezing
from qomb.hybrid.papers.bohnmann2025 import (
    ANCILLA,
    PROBE_LABELS_PAPER,
    SOURCE_DELTA,
    Fig2Config,
    initial_state,
    postselected_gkp_round,
    probe_betas,
    run_fig2,
    split_label_repo,
    squeezing_parameter,
)
from qomb.hybrid.referees import displaced_squeezed as ref

# Mandatory gates (handoff section 7).
PROBABILITY_TOLERANCE = 1e-11
CHARACTERISTIC_TOLERANCE = 1e-10
SQUEEZING_TOLERANCE = 1e-9
LOGICAL_TOLERANCE = 1e-9
DELTA_Z_TOLERANCE = 1e-9
PANEL_LABEL_TOLERANCE = 0.015

# Source-locked targets for Delta=0.3.
EXPECTED = {
    "a": {"delta_x": 3.333333333333333, "cumulative": 1.0},
    "c1": {"delta_x": 0.469718639349825, "conditional": 0.5, "cumulative": 0.5},
    "c2": {"delta_x": 0.359254161302842, "conditional": 0.75, "cumulative": 0.375},
}

# Two-digit labels as displayed by the source figure.
PANEL_LABELS = {"a": 3.33, "c1": 0.47, "c2": 0.36}


@pytest.fixture(scope="module")
def result():
    return run_fig2(Fig2Config(rounds=2))


# ------------------------------------------------------------------ circuit


def test_split_uses_the_converted_label_not_the_paper_label():
    """The circuit must be driven by sqrt(pi/2), never the source's sqrt(pi)."""

    assert split_label_repo() == pytest.approx(math.sqrt(math.pi / 2), abs=2e-15)
    assert abs(split_label_repo() - math.sqrt(math.pi)) > 0.36


def test_squeezing_parameter_matches_the_source():
    assert squeezing_parameter(0.3) == pytest.approx(1.203972804325936, abs=1e-15)


def test_postselection_is_nondestructive_and_restores_the_ancilla():
    """Round 2 may only reuse the wire if Z=+1 really leaves it in |0>."""

    state = initial_state(SOURCE_DELTA)
    round_result = postselected_gkp_round(state)
    accepted = round_result.accepted_state
    assert accepted.num_qubits == 1
    assert sorted(accepted.branches) == [0]
    probabilities = accepted.qubit_probabilities((ANCILLA,))
    assert probabilities[0] == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------- probabilities (7.1)


def test_probe_set_covers_the_declared_points():
    """Zero, both stabilizers, both logicals, and genuine off-axis points."""

    assert PROBE_LABELS_PAPER[0] == 0.0
    assert 2 * math.sqrt(math.pi) in PROBE_LABELS_PAPER
    assert 2j * math.sqrt(math.pi) in PROBE_LABELS_PAPER
    assert math.sqrt(math.pi) in PROBE_LABELS_PAPER
    assert 1j * math.sqrt(math.pi) in PROBE_LABELS_PAPER
    off_axis = [
        label
        for label in PROBE_LABELS_PAPER
        if abs(label.real) > 1e-12 and abs(label.imag) > 1e-12
    ]
    assert len(off_axis) >= 4
    assert probe_betas().shape == (len(PROBE_LABELS_PAPER), 2)


@pytest.mark.parametrize("key", ["c1", "c2"])
def test_conditional_probability_matches_the_gram_formula(result, key):
    checkpoint = result.by_key(key)
    assert checkpoint.conditional_probability == pytest.approx(
        EXPECTED[key]["conditional"], abs=PROBABILITY_TOLERANCE
    )
    assert checkpoint.conditional_probability_error <= PROBABILITY_TOLERANCE


@pytest.mark.parametrize("key", ["a", "c1", "c2"])
def test_cumulative_probability_matches_the_gram_formula(result, key):
    checkpoint = result.by_key(key)
    assert checkpoint.cumulative_probability == pytest.approx(
        EXPECTED[key]["cumulative"], abs=PROBABILITY_TOLERANCE
    )
    assert checkpoint.cumulative_probability_error <= PROBABILITY_TOLERANCE


def test_success_probability_is_not_trivially_one(result):
    """Guard against a driver that silently renormalizes the postselection away."""

    assert result.by_key("c2").cumulative_probability < 0.4


def test_probability_closure_over_both_outcomes():
    """No probability may leak: the accepted and rejected branches must sum to one.

    Postselection only reports the branch it keeps, so this is the check that the
    discarded weight is real rather than lost.
    """

    from qomb.hybrid.measurements import projective_measurement
    from qomb.hybrid.papers.bohnmann2025 import postselected_gkp_round

    state = initial_state(SOURCE_DELTA)
    for _ in range(2):
        round_result = postselected_gkp_round(state)
        branches = projective_measurement(
            round_result.pre_measurement_state, (ANCILLA,), bases=("Z",)
        )
        total = sum(branch.probability for branch in branches)
        assert total == pytest.approx(1.0, abs=1e-11)
        state = round_result.accepted_state


def test_accepted_states_have_unit_norm(result):
    """Trace closure on every coherent checkpoint."""

    for key in ("a", "c1", "c2"):
        assert result.by_key(key).state.norm() == pytest.approx(1.0, abs=1e-11)
    assert result.by_key("b").state.norm() == pytest.approx(1.0, abs=1e-11)


# ---------------------------------------------------- characteristic (7.1)


@pytest.mark.parametrize("key", ["a", "b", "c1", "c2"])
def test_native_characteristic_matches_the_independent_referee(result, key):
    assert result.by_key(key).characteristic_max_error <= CHARACTERISTIC_TOLERANCE


# -------------------------------------------------- effective squeezing (7.1)


@pytest.mark.parametrize("key", ["a", "c1", "c2"])
def test_effective_squeezing_matches_the_source_target(result, key):
    checkpoint = result.by_key(key)
    assert checkpoint.delta_x.delta == pytest.approx(
        EXPECTED[key]["delta_x"], abs=SQUEEZING_TOLERANCE
    )


@pytest.mark.parametrize("key", ["a", "b", "c1", "c2"])
def test_effective_squeezing_matches_the_referee(result, key):
    checkpoint = result.by_key(key)
    assert checkpoint.delta_x_error <= SQUEEZING_TOLERANCE
    assert checkpoint.delta_z_error <= SQUEEZING_TOLERANCE


@pytest.mark.parametrize("key", ["a", "b", "c1", "c2"])
def test_delta_z_is_preserved_at_the_source_value(result, key):
    """The LCU acts only along q, so Delta_Z must not move."""

    assert result.by_key(key).delta_z.delta == pytest.approx(
        SOURCE_DELTA, abs=DELTA_Z_TOLERANCE
    )


@pytest.mark.parametrize("key", ["a", "c1", "c2"])
def test_two_digit_panel_labels(result, key):
    """The weaker, source-facing visual gate."""

    assert result.by_key(key).delta_x.delta == pytest.approx(
        PANEL_LABELS[key], abs=PANEL_LABEL_TOLERANCE
    )


def test_squeezing_improves_monotonically(result):
    deltas = [result.by_key(key).delta_x.delta for key in ("a", "c1", "c2")]
    assert deltas[0] > deltas[1] > deltas[2]


# ------------------------------------------------------- coherence (7.1)


def test_endpoint_coefficients_are_exactly_one_two_one(result):
    assert result.endpoint_ratio == pytest.approx((1.0, 2.0, 1.0), abs=1e-15)
    assert result.endpoint_coefficients == pytest.approx((0.25, 0.5, 0.25), abs=1e-15)


def test_endpoint_positions_are_the_source_lattice(result):
    positions = [value.real for value in result.endpoint_labels_paper]
    assert positions == pytest.approx(
        [2 * math.sqrt(math.pi), 0.0, -2 * math.sqrt(math.pi)], abs=1e-15
    )


def test_accepted_state_is_coherent_not_a_mixture():
    """The load-bearing physics claim: cross terms are never dropped.

    The incoherent mixture of the same two displaced endpoints has
    ``Delta_X = 1/Delta``, exactly like the unimproved input, because the
    interference is what narrows the distribution.  If the two agreed, the
    reproduction would be worthless.
    """

    coherent = ref.lcu_state(1, SOURCE_DELTA)
    incoherent = ref.split_paths_mixture(SOURCE_DELTA)
    assert coherent.effective_squeezing("X") == pytest.approx(0.469718639349825, abs=1e-12)
    assert incoherent.effective_squeezing("X") == pytest.approx(1.0 / SOURCE_DELTA, abs=1e-12)
    assert abs(coherent.effective_squeezing("X") - incoherent.effective_squeezing("X")) > 2.8


def test_q_marginal_cannot_distinguish_the_mixture_from_the_lcu(result):
    """The q marginal is blind to the LCU; only coherence-sensitive probes see it.

    (b) and (c1) put identical mass at ``q = +-sqrt(pi)``: the lobes are
    ``2 sqrt(pi) = 3.54`` apart with width ``Delta = 0.3``, so the cross term in
    ``|psi(q)|^2`` underflows.  Locking this stops anyone from "validating" the
    reproduction with a position histogram, which would pass on a state with the
    wrong physics.
    """

    axis = np.linspace(-8.0, 8.0, 801) * math.sqrt(2.0)
    mixture = np.asarray(result.by_key("b").state.quadrature_marginal(0, axis, normalize=True))
    coherent = np.asarray(result.by_key("c1").state.quadrature_marginal(0, axis, normalize=True))
    assert np.max(np.abs(mixture - coherent)) <= 1e-12

    # ...while Delta_X, which is coherence sensitive, separates them completely.
    assert abs(result.by_key("b").delta_x.delta - result.by_key("c1").delta_x.delta) > 2.8


def test_p_marginal_reveals_the_coherence(result):
    """The p marginal must show fringes for the LCU and none for the mixture."""

    axis = np.linspace(-8.0, 8.0, 1401) * math.sqrt(2.0)
    mixture = np.asarray(result.by_key("b").state.quadrature_marginal(
        0, axis, angle=math.pi / 2.0, normalize=True
    ))
    coherent = np.asarray(result.by_key("c1").state.quadrature_marginal(
        0, axis, angle=math.pi / 2.0, normalize=True
    ))

    # The mixture's p marginal is the smooth squeezed envelope: strictly
    # unimodal, so it has exactly one interior local maximum.
    def interior_peaks(values):
        return int(np.sum((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])))

    assert interior_peaks(mixture) == 1
    assert interior_peaks(coherent) >= 5
    assert np.max(np.abs(mixture - coherent)) > 0.1


def test_checkpoint_b_is_declared_incoherent_and_unimproved(result):
    """(b) is the one panel that is genuinely a mixture."""

    checkpoint = result.by_key("b")
    assert checkpoint.is_coherent is False
    assert checkpoint.delta_x.delta == pytest.approx(1.0 / SOURCE_DELTA, abs=SQUEEZING_TOLERANCE)


def test_other_checkpoints_are_declared_coherent(result):
    for key in ("a", "c1", "c2"):
        assert result.by_key(key).is_coherent is True


# --------------------------------------------------- logical type (7.1)


@pytest.mark.parametrize(("key", "rounds"), [("c1", 1), ("c2", 2)])
def test_logical_type_sign_and_magnitude(result, key, rounds):
    """``<Z_L>_n = (-1)^n exp(-pi Delta^2/4)``: odd rounds |1_L>, even |0_L>."""

    want = (-1.0) ** rounds * math.exp(-math.pi * SOURCE_DELTA**2 / 4.0)
    got = result.by_key(key).logical_z_expectation
    assert got is not None
    assert got.real == pytest.approx(want, abs=LOGICAL_TOLERANCE)
    assert abs(got.imag) <= LOGICAL_TOLERANCE
    assert abs(want) == pytest.approx(0.931754571099376, abs=1e-15)


def test_logical_type_alternates(result):
    assert result.by_key("c1").logical_z_expectation.real < 0.0
    assert result.by_key("c2").logical_z_expectation.real > 0.0


# ------------------------------------------------- referee independence


def test_referee_closed_form_agrees_with_the_grid_quadrature():
    """Two independent referee routes must agree before either judges the native path."""

    for rounds in (0, 1, 2):
        ensemble = ref.lcu_state(rounds, SOURCE_DELTA)
        grid = ref.GridWavefunction(ensemble, half_width=40.0, points=400_001)
        assert grid.norm_squared() == pytest.approx(ensemble.norm_squared(), abs=1e-9)
        for label in PROBE_LABELS_PAPER:
            assert grid.weyl_matrix_element(label) == pytest.approx(
                ensemble.weyl_matrix_element(label), abs=1e-8
            )


def test_grid_referee_is_converged_at_its_declared_settings():
    """Report the convergence witness rather than assume the grid is fine."""

    ensemble = ref.lcu_state(2, SOURCE_DELTA)
    report = ref.GridWavefunction(ensemble, half_width=40.0, points=400_001).convergence_report(
        2 * math.sqrt(math.pi)
    )
    assert report["halved_resolution_difference"] <= 1e-9
    assert report["narrowed_domain_difference"] <= 1e-9


def test_gram_formula_agrees_with_the_ensemble_closed_form():
    """The two closed forms are written independently; they must still agree."""

    for rounds in (0, 1, 2, 3):
        ensemble = ref.lcu_state(rounds, SOURCE_DELTA)
        assert ensemble.norm_squared() == pytest.approx(
            ref.cumulative_success_probability(rounds, SOURCE_DELTA), abs=1e-14
        )
        assert ensemble.stabilizer_expectation("X").real == pytest.approx(
            ref.stabilizer_ratio(rounds, SOURCE_DELTA), abs=1e-14
        )


def test_referee_does_not_import_the_production_path():
    """Structural guard: agreement must be evidence, not tautology.

    Parses the import graph rather than grepping the text, so the module's own
    prose about what it refuses to import cannot trip the check.
    """

    import ast
    import inspect

    tree = ast.parse(inspect.getsource(ref))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(alias.name for alias in node.names)

    assert imported <= {"numpy", "np", "math", "dataclasses", "dataclass", "typing",
                        "Any", "Literal", "Sequence", "__future__", "annotations"}
    for forbidden in ("bohnmann2025", "SparseThetaKet", "GKPThetaState", "qomb"):
        assert not any(forbidden in name for name in imported)


# ------------------------------------------------------------ robustness


@pytest.mark.parametrize("delta", [0.25, 0.3, 0.4])
def test_reproduction_is_not_overfitted_to_one_delta(delta):
    """The contract must hold away from the source's single stated value."""

    result = run_fig2(Fig2Config(delta=delta, rounds=2))
    for key in ("a", "c1", "c2"):
        checkpoint = result.by_key(key)
        assert checkpoint.delta_x_error <= SQUEEZING_TOLERANCE
        assert checkpoint.cumulative_probability_error <= PROBABILITY_TOLERANCE
        assert checkpoint.characteristic_max_error <= CHARACTERISTIC_TOLERANCE
    assert result.by_key("a").delta_x.delta == pytest.approx(1.0 / delta, abs=SQUEEZING_TOLERANCE)


def test_three_rounds_still_track_the_referee():
    """Nothing in the contract may depend on stopping at two rounds."""

    result = run_fig2(Fig2Config(rounds=3))
    checkpoint = result.by_key("c3")
    assert checkpoint.delta_x_error <= SQUEEZING_TOLERANCE
    assert checkpoint.cumulative_probability_error <= PROBABILITY_TOLERANCE
    assert checkpoint.logical_z_expectation.real < 0.0  # odd round -> |1_L>


def test_component_growth_is_reported(result):
    """Raw component counts must be observable, not hidden."""

    assert result.by_key("a").component_count == 1
    assert result.by_key("c1").component_count == 2
    assert result.by_key("c2").component_count == 4


def test_config_rejects_nonsense():
    with pytest.raises(ValueError):
        Fig2Config(rounds=0)
    with pytest.raises(ValueError):
        Fig2Config(delta=-1.0)
    with pytest.raises(ValueError, match="refined cutoff"):
        Fig2Config(wigner_cutoff=20.0, wigner_refined_cutoff=10.0)


# ------------------------------------------------------------ Wigner referee


def test_referee_wigner_integrates_to_the_success_probability():
    """``Int W dq dp`` must equal ``<psi|psi>``, which is ``P_n`` for an LCU state.

    This ties the Wigner referee to the *probability* contract through a
    completely different route than the Gram formula, so a scale error in either
    cannot hide.
    """

    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    q = np.linspace(-12.0, 12.0, 1501)
    p = np.linspace(-30.0, 30.0, 3001)
    grid_q, grid_p = np.meshgrid(q, p, indexing="ij")
    for rounds in (0, 1, 2):
        ensemble = ref.lcu_state(rounds, SOURCE_DELTA)
        wigner = ensemble.wigner(grid_q, grid_p)
        mass = float(trapezoid(trapezoid(wigner.real, p, axis=1), q))
        assert mass == pytest.approx(ensemble.norm_squared(), abs=1e-9)
        assert mass == pytest.approx(
            ref.cumulative_success_probability(rounds, SOURCE_DELTA), abs=1e-9
        )
        assert float(np.max(np.abs(wigner.imag))) <= 1e-12


def test_referee_wigner_q_marginal_reproduces_the_wavefunction():
    """``Int W dp = |psi(q)|^2`` is the defining marginal property."""

    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    q = np.linspace(-12.0, 12.0, 1501)
    p = np.linspace(-30.0, 30.0, 3001)
    grid_q, grid_p = np.meshgrid(q, p, indexing="ij")
    ensemble = ref.lcu_state(2, SOURCE_DELTA)
    marginal = trapezoid(ensemble.wigner(grid_q, grid_p).real, p, axis=1)
    assert np.max(np.abs(marginal - np.abs(ensemble.values(q)) ** 2)) <= 1e-9


@pytest.mark.parametrize("delta", [0.3, 1.0])
def test_referee_wigner_matches_the_analytic_squeezed_gaussian(delta):
    """``W = (1/pi) exp(-q^2/D^2 - p^2 D^2)`` for the squeezed vacuum."""

    q = np.linspace(-3.0, 3.0, 21)
    grid_q, grid_p = np.meshgrid(q, q, indexing="ij")
    got = ref.squeezed_vacuum(delta).wigner(grid_q, grid_p).real
    want = np.exp(-(grid_q**2) / delta**2 - grid_p**2 * delta**2) / math.pi
    assert np.max(np.abs(got - want)) <= 1e-14


def test_referee_wigner_repo_conversion_is_unit_normalized():
    """``W_R(X,P) = W_B(X/sqrt2, P/sqrt2)/2`` must integrate to one on (X,P)."""

    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    x = np.linspace(-16.0, 16.0, 1601)
    p = np.linspace(-40.0, 40.0, 4001)
    grid_x, grid_p = np.meshgrid(x, p, indexing="ij")
    values = ref.lcu_state(2, SOURCE_DELTA).wigner_repo(grid_x, grid_p, normalize=True).real
    assert float(trapezoid(trapezoid(values, p, axis=1), x)) == pytest.approx(1.0, abs=1e-9)


def test_wigner_request_is_rejected_before_any_contraction():
    """The resource check must fail closed, and must fail *early*.

    A rejection after the contraction would be a report of a cost already paid
    rather than a guard against paying it, so this asserts the request is refused
    at the declared limits and annotates the caller with what it would have cost.
    """

    from qomb.hybrid.observables.wigner import wigner_grid
    from qomb.hybrid.states.sparse_theta import (
        SparseThetaLimits,
        SparseThetaResourceError,
    )

    state = initial_state(SOURCE_DELTA)
    with pytest.raises(SparseThetaResourceError, match="query_points") as excinfo:
        wigner_grid(
            state,
            characteristic_cutoff=20.0,
            characteristic_spacing=0.2,
            grid_points=256,
            limits=SparseThetaLimits(max_query_points=1000),
        )
    record = excinfo.value.wigner_resource_record
    assert record["rejected"] is True
    assert record["query_points_K"] > 1000

    with pytest.raises(SparseThetaResourceError, match="query_work_units"):
        wigner_grid(
            state,
            characteristic_cutoff=20.0,
            characteristic_spacing=0.2,
            grid_points=256,
            limits=SparseThetaLimits(max_query_points=10**9, max_query_work_units=10),
        )


def test_production_wigner_request_needs_no_declared_enlargement():
    """The anisotropic cutoff retired the panels' limit override.

    This replaces `test_default_wigner_request_needs_the_declared_enlargement`,
    which existed to fail exactly when this landed rather than let a stale
    enlargement survive as cargo cult.  A square box sized by the slow beta_X
    axis forced K=40401; truncating each axis on its own decay gives K=14271,
    inside the stock default, so the panels now declare nothing.
    """

    from qomb.hybrid.observables.wigner import wigner_grid
    from qomb.hybrid.papers.bohnmann2025 import wigner_limits
    from qomb.hybrid.states.sparse_theta import SparseThetaLimits

    config = Fig2Config()
    assert wigner_limits(config) is None  # no enlargement for the panels

    state = initial_state(SOURCE_DELTA)
    result = wigner_grid(
        state,
        characteristic_cutoff=config.wigner_cutoff,
        characteristic_spacing=config.wigner_spacing,
        grid_points=config.wigner_grid_points,
        limits=wigner_limits(config),
    )
    preflight = result.diagnostics["resource_preflight"]
    k = int(preflight["query_points_K"])
    assert k == 14271
    assert k <= SparseThetaLimits().max_query_points
    assert int(preflight["work_units"]) < SparseThetaLimits().max_query_work_units
    assert preflight["limits_source"] == "propagated from state"


def test_refined_rerun_is_the_only_request_still_declaring_an_enlargement():
    """The convergence rerun enlarges the box on purpose, so it must declare.

    Its beta_X box is deliberately wider than production's, which is the whole
    point of the check; shrinking it to fit the stock default would be tuning a
    convergence gate to a resource budget.
    """

    from qomb.hybrid.observables.wigner import wigner_grid
    from qomb.hybrid.papers.bohnmann2025 import wigner_refined_limits
    from qomb.hybrid.states.sparse_theta import SparseThetaLimits

    config = Fig2Config()
    state = initial_state(SOURCE_DELTA)
    result = wigner_grid(
        state,
        characteristic_cutoff=config.wigner_refined_cutoff,
        characteristic_spacing=config.wigner_spacing,
        grid_points=config.wigner_grid_points,
        limits=wigner_refined_limits(config),
    )
    k = int(result.diagnostics["resource_preflight"]["query_points_K"])
    assert k == 17821
    assert k > SparseThetaLimits().max_query_points  # genuinely needs the override
    assert k <= config.wigner_refined_max_query_points
    # The declaration is a measured fit, not a round number pulled upward.
    assert config.wigner_refined_max_query_points < 3 * k


def test_anisotropic_cutoff_keeps_the_x_axis_and_only_trims_dead_p_points():
    """The rectangular box must not weaken the truncation that actually binds.

    beta_X sets the error and is untouched; beta_P is cut only where |chi| is
    already far below what the beta_X face discards.  Asserting the *ordering*
    of the two boundary moduli is what makes this a physics check rather than a
    point-count check.

    The state under test is the two-round (c2) ket, not the squeezed-vacuum
    input: the beta_P comb only exists once the LCU rounds have built it, so the
    input would not exercise the constraint that fixes cutoff_p at all.
    """

    from qomb.hybrid.observables.wigner import wigner_grid
    from qomb.hybrid.states.sparse_theta import SparseThetaLimits

    config = Fig2Config()
    cutoff_x, cutoff_p = config.wigner_cutoff
    assert cutoff_x == pytest.approx(20.0 * math.sqrt(2.0))
    assert cutoff_p == pytest.approx(7.0 * math.sqrt(2.0))

    state = initial_state(SOURCE_DELTA)
    for _ in range(2):
        state = postselected_gkp_round(state).accepted_state
    mixture = state.trace_qubits()

    on_x = abs(complex(mixture.characteristic((cutoff_x, 0.0), normalize=True)))
    on_p = abs(complex(mixture.characteristic((0.0, cutoff_p), normalize=True)))
    # The P face discards far less than the X face already does.
    assert on_p < on_x
    assert on_p < 1e-9

    # The last significant P comb peak (at 4 sqrt(pi) = 7.09) is INSIDE the box.
    # A Gaussian-envelope estimate would put cutoff_p near 5.4 and cut through it.
    comb_peak = 4.0 * math.sqrt(math.pi)
    peak = abs(complex(mixture.characteristic((0.0, comb_peak), normalize=True)))
    assert peak > 1e-3
    assert comb_peak < cutoff_p

    # And the square box it replaces gives the same answer where it matters.
    square = wigner_grid(
        state,
        characteristic_cutoff=cutoff_x,
        characteristic_spacing=config.wigner_spacing,
        grid_points=config.wigner_grid_points,
        report_box=config.wigner_report_box,
        limits=SparseThetaLimits(max_query_points=10**9),
    )
    rectangular = wigner_grid(
        state,
        characteristic_cutoff=config.wigner_cutoff,
        characteristic_spacing=config.wigner_spacing,
        grid_points=config.wigner_grid_points,
        report_box=config.wigner_report_box,
    )
    assert np.max(np.abs(rectangular.wigner - square.wigner)) <= 1e-12
    assert (
        rectangular.diagnostics["resource_preflight"]["query_points_K"]
        < square.diagnostics["resource_preflight"]["query_points_K"]
    )


def test_two_round_state_coalesces_four_paths_to_three_endpoints():
    """The handoff's section-4 identity: raw 4 paths -> 3 endpoints, 1:2:1.

    The middle endpoint is reached by two distinct paths whose Gaussians are
    structurally identical, so exact coalescing must merge them and only them.
    """

    state = initial_state(SOURCE_DELTA)
    for _ in range(2):
        state = postselected_gkp_round(state).accepted_state

    raw = sum(len(s.components) for s in state.branches.values())
    # SparseThetaKet coalesces in place, so the raw state must be kept on a
    # copy; comparing the result against the mutated original would compare a
    # state to itself and assert nothing.
    compact = state.copy().coalesce_exact_gaussian_components()
    coalesced = sum(len(s.components) for s in compact.branches.values())
    assert raw == 4
    assert coalesced == 3
    assert sum(len(s.components) for s in state.branches.values()) == 4

    # Coalescing is an algebraic identity: the physics may not move.
    for beta in probe_betas():
        assert compact.characteristic(beta, normalize=True) == pytest.approx(
            state.characteristic(beta, normalize=True), abs=2e-12
        )


def test_mixture_wigner_has_no_cross_terms():
    """The traced split must be exactly the sum of its two members.

    A coherent superposition of the same two endpoints is a *different* state,
    so the two must differ visibly -- that difference is the interference.
    """

    q = np.linspace(-6.0, 6.0, 121)
    grid_q, grid_p = np.meshgrid(q, q, indexing="ij")
    mixture = ref.split_paths_mixture(SOURCE_DELTA)
    members = sum(member.wigner(grid_q, grid_p) for member in mixture.members)
    assert np.max(np.abs(mixture.wigner(grid_q, grid_p) - members)) <= 1e-15

    coherent = ref.lcu_state(1, SOURCE_DELTA).wigner(grid_q, grid_p).real
    assert np.max(np.abs(mixture.wigner(grid_q, grid_p).real - coherent)) > 0.1


def test_coalescing_never_makes_the_point_b_mixture_coherent(result):
    """Coalescing must not turn the traced split into an LCU state.

    Point (b) is the one checkpoint where coherence is genuinely absent. Its two
    branches hold structurally *identical* Gaussians -- they differ only by the
    ancilla bitstring that has been traced out -- so a merge keyed on the
    descriptor alone would collapse them into one coherent component and
    manufacture the interference the postselection has not yet bought. The
    branches are separate superpositions, which is what makes that unreachable.
    """

    checkpoint = {c.key: c for c in result.checkpoints}["b"]
    mixture = checkpoint.state
    assert not checkpoint.is_coherent

    compact = mixture.coalesce_exact_gaussian_components()
    # Two branches in, two branches out: nothing merged across the trace.
    assert len(compact.branches) == len(mixture.branches) == 2
    assert compact.theta_components == mixture.theta_components == 2
    assert checkpoint.component_count == 2
    assert checkpoint.coalesced_component_count == 2

    # The physics is untouched, and still incoherent: Delta_X stays at 1/Delta
    # rather than collapsing to the coherent (c1) value.
    assert compact.characteristic((0.0, 0.0), normalize=True) == pytest.approx(
        mixture.characteristic((0.0, 0.0), normalize=True), abs=1e-14
    )
    incoherent_delta_x = effective_gkp_squeezing(compact, "X").delta
    assert incoherent_delta_x == pytest.approx(1.0 / SOURCE_DELTA, abs=1e-9)
    assert abs(incoherent_delta_x - EXPECTED["c1"]["delta_x"]) > 2.8


def test_figure2_component_progression_is_raw_1_2_4_and_coalesced_1_2_3(result):
    """The reported reduction, checkpoint by checkpoint.

    The ket sequence (a) -> (c1) -> (c2) grows 1 -> 2 -> 4 raw paths; only the
    second cycle's two middle paths coincide, so coalescing gives 1 -> 2 -> 3.
    """

    checkpoints = {c.key: c for c in result.checkpoints}
    raw = tuple(checkpoints[key].component_count for key in ("a", "c1", "c2"))
    coalesced = tuple(
        checkpoints[key].coalesced_component_count for key in ("a", "c1", "c2")
    )
    assert raw == (1, 2, 4)
    assert coalesced == (1, 2, 3)
