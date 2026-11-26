"""Certified finite-grid Wigner request against the analytic oracle (WP3).

The production path (``observables.wigner``) never sees a coherent/cat closed
form; the referee (``referees.cat_wigner``) never touches the theta backend.
Agreement between them is therefore evidence, not a tautology.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    Guarantee,
    SparseThetaKet,
    SparseThetaLimits,
    SparseThetaResourceError,
    ThetaComponent,
    ThetaSuperposition,
    hadamard,
    mode,
    qubit,
    z_conditioned_displacement,
)
from qomb.hybrid.measurements import projective_measurement
from qomb.hybrid.observables import WignerDiscretization, wigner_grid
from qomb.hybrid.referees import cat_wigner as ref
from qomb.state import GKPThetaState

# Gates from the execution plan (WP3).
WIGNER_ANALYTIC_TOL = 2e-9
WIGNER_MASS_TOL = 2e-8
WIGNER_IMAG_TOL = 1e-10
WIGNER_PARITY_TOL = 2e-8

REPORT_BOX = 6.0


def _cutoff_for(alpha: float) -> float:
    """Adopted rule in canonical beta units.

    The historical hbar=2/interleaved rule ``2|alpha|+8`` must be multiplied
    by ``sqrt(2)`` before it is passed to the public hbar=1/qqpp Wigner API:
    Weyl-generator coefficients scale inversely to quadrature coordinates.
    The resulting boundary is several canonical vacuum widths beyond the cat
    interference ring; the discarded ``|chi|`` is reported by every request
    and asserted below.
    """

    return math.sqrt(2.0) * (2.0 * abs(alpha) + 8.0)


def _fig27_state(alpha: complex) -> tuple[SparseThetaKet, object, object]:
    ancilla = qubit("anc")
    oscillator = mode("osc")
    state = SparseThetaKet.vacuum(1, (oscillator,), qubit_wires=(ancilla,))
    state.apply_qubit_unitary(hadamard(ancilla))
    state.apply_z_controlled_gaussian(z_conditioned_displacement(ancilla, oscillator, alpha))
    state.apply_qubit_unitary(hadamard(ancilla))
    return state, ancilla, oscillator


def _wigner_of(state, alpha, **kwargs):
    return wigner_grid(
        state,
        characteristic_cutoff=kwargs.pop("characteristic_cutoff", _cutoff_for(alpha)),
        characteristic_spacing=kwargs.pop("characteristic_spacing", math.sqrt(2.0) * 0.25),
        grid_points=kwargs.pop("grid_points", 256),
        report_box=kwargs.pop("report_box", REPORT_BOX),
        **kwargs,
    )


def _analytic_on(result, expected) -> np.ndarray:
    x, p = np.meshgrid(result.x, result.p, indexing="ij")
    return ref.wigner(expected, x, p).real


def _report_mask(result) -> np.ndarray:
    x, p = np.meshgrid(result.x, result.p, indexing="ij")
    return (np.abs(x) <= REPORT_BOX) & (np.abs(p) <= REPORT_BOX)


# --------------------------------------------------------------------------
# Discretization bookkeeping
# --------------------------------------------------------------------------


def test_discretization_derives_grid_from_beta_sampling():
    disc = WignerDiscretization(
        characteristic_cutoff=12.0, characteristic_spacing=0.25, grid_points=256
    )
    assert disc.grid_spacing == pytest.approx(2 * math.pi / (256 * 0.25))
    assert disc.grid_half_width == pytest.approx(math.pi / 0.25)
    np.testing.assert_allclose(disc.axis()[128], 0.0, atol=0.0)
    np.testing.assert_allclose(disc.beta_axis()[128], 0.0, atol=0.0)


def test_discretization_rejects_a_cutoff_wider_than_the_sampled_box():
    with pytest.raises(ValueError, match="cannot hold characteristic_cutoff"):
        WignerDiscretization(
            characteristic_cutoff=40.0, characteristic_spacing=0.25, grid_points=256
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"characteristic_cutoff": 0.0, "characteristic_spacing": 0.25, "grid_points": 64},
        {"characteristic_cutoff": 4.0, "characteristic_spacing": -0.25, "grid_points": 64},
        {"characteristic_cutoff": 4.0, "characteristic_spacing": 0.25, "grid_points": 65},
    ],
)
def test_discretization_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        WignerDiscretization(**kwargs)


# --------------------------------------------------------------------------
# The certification boundary
# --------------------------------------------------------------------------


def test_finite_grid_wigner_is_never_labelled_exact():
    """A finite FFT of a truncated characteristic is an approximation.

    The backend profile advertises exact *operations*; that label must not leak
    onto this request.
    """

    state, ancilla, _ = _fig27_state(2.0)
    branch = projective_measurement(state, (ancilla,), bases=("Z",))[0]
    result = _wigner_of(branch.normalized_state(), 2.0)
    assert result.guarantee is Guarantee.CERTIFIED_APPROXIMATION
    assert result.guarantee is not Guarantee.EXACT


def test_request_declares_every_discretization_parameter_and_residue():
    state, ancilla, _ = _fig27_state(2.0)
    branch = projective_measurement(state, (ancilla,), bases=("Z",))[0]
    diagnostics = _wigner_of(branch.normalized_state(), 2.0).diagnostics
    for key in (
        "convention",
        "characteristic_cutoff",
        "characteristic_spacing",
        "grid_points",
        "grid_spacing",
        "grid_half_width",
        "integrated_mass",
        "max_imaginary_residue",
        "characteristic_conjugate_symmetry_residue",
        "characteristic_boundary_max_modulus",
        "wigner_box_edge_max_modulus",
        "convergence_cutoff_max_delta",
        "convergence_spacing_max_delta",
    ):
        assert key in diagnostics, f"missing declared diagnostic {key!r}"
    assert diagnostics["convention"]["commutator"] == "[q,p]=i (hbar=1)"


# --------------------------------------------------------------------------
# Vacuum: the simplest closed form, checked independently of the referee
# --------------------------------------------------------------------------


def test_vacuum_wigner_matches_the_closed_form_gaussian():
    """``W_vac(q,p) = exp(-(q^2+p^2))/pi`` when ``hbar=1``."""

    oscillator = mode("osc")
    state = SparseThetaKet.vacuum(0, (oscillator,), qubit_wires=())
    result = _wigner_of(state, 0.0, characteristic_cutoff=10.0)
    x, p = np.meshgrid(result.x, result.p, indexing="ij")
    expected = np.exp(-(x**2 + p**2)) / math.pi
    mask = _report_mask(result)
    assert np.max(np.abs(result.wigner[mask] - expected[mask])) < WIGNER_ANALYTIC_TOL
    assert result.parity_at_origin() == pytest.approx(1.0, abs=WIGNER_PARITY_TOL)


# --------------------------------------------------------------------------
# Figure 27 conditional panels against the analytic oracle
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1.2, 1.4, 2.0])
@pytest.mark.parametrize(
    "basis,outcome,expected_kind",
    [
        ("Z", +1, "even"),
        ("Z", -1, "odd"),
        ("X", +1, "plus"),
        ("X", -1, "minus"),
    ],
)
def test_conditional_wigner_matches_analytic_oracle(alpha, basis, outcome, expected_kind):
    state, ancilla, _ = _fig27_state(alpha)
    branch = next(
        b
        for b in projective_measurement(state, (ancilla,), bases=(basis,))
        if b.outcome == (outcome,)
    )
    expected = {
        "even": lambda: ref.cat_state(alpha, "even"),
        "odd": lambda: ref.cat_state(alpha, "odd"),
        "plus": lambda: ref.coherent_state(alpha),
        "minus": lambda: ref.coherent_state(-alpha),
    }[expected_kind]()

    result = _wigner_of(branch.normalized_state(), alpha)
    mask = _report_mask(result)
    analytic = _analytic_on(result, expected)

    assert np.max(np.abs(result.wigner[mask] - analytic[mask])) < WIGNER_ANALYTIC_TOL
    assert abs(result.diagnostics["integrated_mass"] - 1.0) < WIGNER_MASS_TOL
    assert result.diagnostics["max_imaginary_residue"] < WIGNER_IMAG_TOL


@pytest.mark.parametrize("alpha", [1.2, 1.4, 2.0])
def test_cat_parity_at_the_origin_is_exactly_plus_or_minus_one(alpha):
    """``pi W(0)`` is the photon parity: ``+1`` even, ``-1`` odd."""

    state, ancilla, _ = _fig27_state(alpha)
    branches = {
        b.outcome[0]: b for b in projective_measurement(state, (ancilla,), bases=("Z",))
    }
    even = _wigner_of(branches[+1].normalized_state(), alpha)
    odd = _wigner_of(branches[-1].normalized_state(), alpha)
    assert even.parity_at_origin() == pytest.approx(+1.0, abs=WIGNER_PARITY_TOL)
    assert odd.parity_at_origin() == pytest.approx(-1.0, abs=WIGNER_PARITY_TOL)


@pytest.mark.parametrize("alpha", [1.2, 2.0])
def test_coherent_branch_origin_value_is_the_displaced_gaussian(alpha):
    """``pi W_coh(0) = exp(-2|alpha|^2)``: a value, not just a sign."""

    state, ancilla, _ = _fig27_state(alpha)
    branch = next(
        b for b in projective_measurement(state, (ancilla,), bases=("X",)) if b.outcome == (+1,)
    )
    result = _wigner_of(branch.normalized_state(), alpha)
    assert result.parity_at_origin() == pytest.approx(
        math.exp(-2.0 * alpha**2), abs=WIGNER_PARITY_TOL
    )


def test_display_layer_is_pi_times_the_physical_array():
    """The stored array is physical (integral one); ``pi W`` is display only."""

    state, ancilla, _ = _fig27_state(2.0)
    branch = projective_measurement(state, (ancilla,), bases=("Z",))[0]
    result = _wigner_of(branch.normalized_state(), 2.0)
    np.testing.assert_allclose(result.display_array, math.pi * result.wigner, rtol=0, atol=0)
    integral = np.sum(result.wigner) * result.discretization.grid_spacing**2
    assert integral == pytest.approx(1.0, abs=WIGNER_MASS_TOL)


# --------------------------------------------------------------------------
# Subnormalized vs normalized conditional Wigner
# --------------------------------------------------------------------------


def test_subnormalized_wigner_carries_the_branch_probability():
    """The PRX conditional Wigner is subnormalized; both forms must be available."""

    alpha = 2.0
    state, ancilla, _ = _fig27_state(alpha)
    branch = next(
        b for b in projective_measurement(state, (ancilla,), bases=("Z",)) if b.outcome == (+1,)
    )
    normalized = _wigner_of(branch.normalized_state(), alpha)
    subnormalized = _wigner_of(branch.subnormalized_state, alpha, normalize=False)
    ratio = subnormalized.diagnostics["integrated_mass"]
    assert ratio == pytest.approx(branch.probability, abs=1e-12)
    np.testing.assert_allclose(
        subnormalized.wigner, branch.probability * normalized.wigner, atol=1e-12
    )


# --------------------------------------------------------------------------
# The diagnostics must have teeth
# --------------------------------------------------------------------------


def test_truncation_witness_grows_when_the_cutoff_is_too_small():
    """A deliberately short cutoff must be visible in the reported residues.

    This guards against a vacuously-passing certificate: the boundary modulus
    and the cutoff-convergence delta must both react to a bad setting.
    """

    alpha = 2.0
    state, ancilla, _ = _fig27_state(alpha)
    branch = next(
        b for b in projective_measurement(state, (ancilla,), bases=("Z",)) if b.outcome == (+1,)
    )
    conditional = branch.normalized_state()

    good = _wigner_of(conditional, alpha)
    bad = _wigner_of(conditional, alpha, characteristic_cutoff=6.0)

    assert good.diagnostics["characteristic_boundary_max_modulus"] < 1e-12
    assert bad.diagnostics["characteristic_boundary_max_modulus"] > 1e-3
    assert good.diagnostics["convergence_cutoff_max_delta"] < 1e-6
    assert bad.diagnostics["convergence_cutoff_max_delta"] > 1e-6

    mask = _report_mask(bad)
    analytic = _analytic_on(bad, ref.cat_state(alpha, "even"))
    assert np.max(np.abs(bad.wigner[mask] - analytic[mask])) > WIGNER_ANALYTIC_TOL


def test_box_edge_aliasing_witness_is_negligible_at_the_production_spacing():
    alpha = 2.0
    state, ancilla, _ = _fig27_state(alpha)
    branch = projective_measurement(state, (ancilla,), bases=("Z",))[0]
    result = _wigner_of(branch.normalized_state(), alpha)
    # Box is +/- pi/(sqrt(2)*0.25) = +/-8.89; the cat lobes sit at q=+/-2 sqrt(2), so W has
    # decayed to numerical zero long before the edge.
    assert result.diagnostics["wigner_box_edge_max_modulus"] < 1e-12


def test_wigner_request_rejects_multimode_states():
    a, b = mode("a"), mode("b")
    state = SparseThetaKet.vacuum(0, (a, b), qubit_wires=())
    with pytest.raises(NotImplementedError, match="one mode only"):
        wigner_grid(state, characteristic_cutoff=8.0)


def test_wigner_request_rejects_a_non_state_argument():
    with pytest.raises(TypeError):
        wigner_grid(object(), characteristic_cutoff=8.0)


# ------------------------------------------- fail-before-contraction preflight


def _cat_state(alpha: float = 1.2) -> SparseThetaKet:
    """Two coherent branches of two components each: P = 2^2 + 2^2 = 8.

    The *closing* Hadamard is what makes this a cat: without it the two
    displaced paths sit in separate bitstrings and never interfere.
    """

    state, _, _ = _fig27_state(alpha)
    return state


def _contraction_spy(monkeypatch) -> list[int]:
    """Count every pure-comb pair contraction the theta layer performs.

    ``_cross_theta_log`` imports this symbol lazily, inside the call, so
    patching the module attribute intercepts the real primitive rather than a
    name bound at import time.
    """

    import qomb.kerr_frames as kerr

    calls: list[int] = []
    real = kerr.cross_gaussian_comb_log

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(kerr, "cross_gaussian_comb_log", spy)
    return calls


def test_contraction_spy_counts_a_request_that_is_allowed(monkeypatch) -> None:
    """Positive control: the spy must see work when a request is accepted.

    Without this, a rejection test asserting "zero contractions" would pass
    just as happily against a spy that never intercepts anything.
    """

    calls = _contraction_spy(monkeypatch)
    wigner_grid(_cat_state(), characteristic_cutoff=4.0, grid_points=32)
    assert len(calls) > 0


def test_rejected_wigner_request_performs_zero_pair_contractions(monkeypatch) -> None:
    """An over-budget grid must fail before the first contraction, not after.

    This is the whole point of the preflight: a Wigner grid costs ``K * P``
    contractions, so discovering the budget after the fact would cost exactly
    the minutes the limit exists to prevent.
    """

    calls = _contraction_spy(monkeypatch)
    state = _cat_state()
    limits = SparseThetaLimits(max_query_points=16)

    with pytest.raises(SparseThetaResourceError) as exc_info:
        wigner_grid(
            state,
            characteristic_cutoff=4.0,
            grid_points=64,
            limits=limits,
        )

    assert calls == []
    assert exc_info.value.metric == "query_points"

    # The rejection is reported, not silently absorbed: the record carries the
    # full K/P/work estimate and the limits it was judged against.
    record = exc_info.value.wigner_resource_record
    assert record["rejected"] is True
    assert record["max_query_points"] == 16
    assert record["query_points_K"] > 16
    assert record["pair_contractions_per_point_P"] == 8
    assert record["work_units"] == record["query_points_K"] * 8
    assert record["limits_source"] == "explicit override"


def test_work_unit_rejection_also_precedes_every_contraction(monkeypatch) -> None:
    """The other budget: enough points, but too much K*P work."""

    calls = _contraction_spy(monkeypatch)
    state = _cat_state()
    limits = SparseThetaLimits(
        max_query_points=1_000_000, max_query_work_units=32
    )

    with pytest.raises(SparseThetaResourceError) as exc_info:
        wigner_grid(
            state,
            characteristic_cutoff=4.0,
            grid_points=64,
            limits=limits,
        )

    assert calls == []
    assert exc_info.value.metric == "query_work_units"
    assert exc_info.value.wigner_resource_record["rejected"] is True


def _duplicate_endpoint_state() -> SparseThetaKet:
    """One branch holding the same displaced Gaussian twice: P = 4 -> 1."""

    endpoint = GKPThetaState.vacuum(1)
    endpoint.displace([0.8, 0.0])
    return SparseThetaKet(
        0,
        (mode("osc"),),
        {
            0: ThetaSuperposition(
                (ThetaComponent(0.5, endpoint), ThetaComponent(0.5, endpoint))
            )
        },
    )


def test_coalescing_lowers_the_work_the_preflight_judges() -> None:
    """The preflight must judge the work performed, not the raw cost.

    A budget that only the coalesced cost fits must be accepted -- which is only
    sound because coalescing is pure descriptor algebra that performs no
    contraction of its own, and so can legitimately run ahead of the check.
    """

    state = _duplicate_endpoint_state()
    result = wigner_grid(
        state, characteristic_cutoff=4.0, grid_points=32, coalesce=True
    )
    record = result.diagnostics["resource_preflight"]
    assert record["coalescing_applied"] is True
    assert record["raw_theta_components"] == 2
    assert record["coalesced_theta_components"] == 1
    assert record["raw_pair_contractions_per_point"] == 4
    assert record["pair_contractions_per_point_P"] == 1
    assert record["work_units_formula"].startswith("work = K * P")

    # The raw cost would have blown this budget; the coalesced cost fits.
    k = int(record["query_points_K"])
    assert record["work_units"] == k
    tight = SparseThetaLimits(max_query_work_units=2 * k)
    assert k <= 2 * k < 4 * k
    accepted = wigner_grid(
        state, characteristic_cutoff=4.0, grid_points=32, limits=tight
    )
    assert accepted.diagnostics["resource_preflight"]["work_units"] == k
    with pytest.raises(SparseThetaResourceError):
        wigner_grid(
            state,
            characteristic_cutoff=4.0,
            grid_points=32,
            limits=tight,
            coalesce=False,
        )


# ----------------------------------------------- anisotropic (rectangular) cutoff


def test_scalar_cutoff_is_exactly_the_isotropic_pair() -> None:
    """A scalar must keep meaning a square box, byte for byte.

    Every existing caller (Liu Figure 27 included) passes a scalar, so the
    scalar path is the compatibility contract: it is kept verbatim rather than
    widened to a pair, because `reproduce_liu2026_fig27` stores the attribute
    straight into an NPZ where a pair would silently change the array shape.
    """

    disc = WignerDiscretization(
        characteristic_cutoff=6.0, characteristic_spacing=0.25, grid_points=64
    )
    assert disc.characteristic_cutoff == 6.0
    assert isinstance(disc.characteristic_cutoff, float)
    assert disc.cutoff_xp == (6.0, 6.0)
    assert disc.is_anisotropic is False
    assert disc.as_dict()["characteristic_cutoff"] == 6.0

    state = _cat_state()
    scalar = wigner_grid(state, characteristic_cutoff=6.0, grid_points=64)
    pair = wigner_grid(state, characteristic_cutoff=(6.0, 6.0), grid_points=64)
    assert np.array_equal(scalar.wigner, pair.wigner)
    assert (
        scalar.diagnostics["characteristic_evaluations"]
        == pair.diagnostics["characteristic_evaluations"]
    )


def test_rectangular_cutoff_evaluates_fewer_points_and_records_both_axes() -> None:
    disc = WignerDiscretization(
        characteristic_cutoff=(8.0, 3.0), characteristic_spacing=0.25, grid_points=64
    )
    assert disc.cutoff_xp == (8.0, 3.0)
    assert disc.is_anisotropic is True
    record = disc.as_dict()
    assert record["characteristic_cutoff_x"] == 8.0
    assert record["characteristic_cutoff_p"] == 3.0
    assert record["characteristic_cutoff_is_anisotropic"] is True

    state = _cat_state()
    square = wigner_grid(state, characteristic_cutoff=8.0, grid_points=64)
    narrow = wigner_grid(state, characteristic_cutoff=(8.0, 3.0), grid_points=64)
    assert (
        narrow.diagnostics["characteristic_evaluations"]
        < square.diagnostics["characteristic_evaluations"]
    )
    # Exactly the points inside the rectangle, counted independently.
    axis = disc.beta_axis()
    bx, bp = np.meshgrid(axis, axis, indexing="ij")
    expected = int(np.sum((np.abs(bx) <= 8.0) & (np.abs(bp) <= 3.0)))
    assert narrow.diagnostics["characteristic_evaluations"] == expected


def test_rectangular_cutoff_witnesses_the_boundary_it_actually_truncates() -> None:
    """Cutting an axis where chi is still alive must show up in the witness.

    This is what stops a rectangular box from being a silent accuracy loss: the
    reported boundary modulus is the largest |chi| discarded on *either* face.
    """

    state = _cat_state(alpha=1.2)
    honest = wigner_grid(state, characteristic_cutoff=(12.0, 12.0), grid_points=128)
    truncated = wigner_grid(state, characteristic_cutoff=(12.0, 1.0), grid_points=128)

    assert honest.diagnostics["characteristic_boundary_max_modulus"] < 1e-12
    # A cutoff_p of 1.0 slices through a live chi, and the witness says so.
    assert truncated.diagnostics["characteristic_boundary_max_modulus"] > 1e-3
    # ...and the answer genuinely moves, so the witness is not decorative.
    assert np.max(np.abs(truncated.wigner - honest.wigner)) > 1e-3


def test_anisotropic_cutoff_rejects_a_malformed_pair() -> None:
    with pytest.raises(ValueError, match="cutoff_x, cutoff_p"):
        WignerDiscretization(
            characteristic_cutoff=(4.0, 4.0, 4.0),
            characteristic_spacing=0.25,
            grid_points=64,
        )
    with pytest.raises(ValueError, match="positive and finite"):
        WignerDiscretization(
            characteristic_cutoff=(4.0, 0.0), characteristic_spacing=0.25, grid_points=64
        )
    # The box test applies to the widest axis.
    with pytest.raises(ValueError, match="cannot hold characteristic_cutoff"):
        WignerDiscretization(
            characteristic_cutoff=(40.0, 1.0), characteristic_spacing=0.25, grid_points=256
        )
