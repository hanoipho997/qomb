"""Convention lock and effective-squeezing contract for the GKP observables.

The displacement conversion is the single load-bearing boundary between the
Bohnmann source convention and the repository, so it is tested as an identity
against operator algebra rather than against a restatement of itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    effective_gkp_squeezing,
    hadamard,
    mode,
    paper_to_repo_displacement,
    qubit,
    repo_to_paper_displacement,
    squeeze,
)
from qomb.hybrid.backends.theta_reference import ThetaReferenceBackend
from qomb.hybrid.ir import HybridCircuit, HybridProgram
from qomb.hybrid.observables.gkp import (
    characteristic_beta,
    delta_from_expectation,
    logical_beta,
    stabilizer_beta,
)
from qomb.hybrid.operations import displacement

ANCILLA = qubit("ancilla")
OSCILLATOR = mode("oscillator")

TOLERANCE = 2e-15


@pytest.mark.parametrize(
    ("paper_label", "expected_repo_label"),
    [
        pytest.param(math.sqrt(math.pi), math.sqrt(math.pi / 2), id="D_B(+sqrt(pi))"),
        pytest.param(-math.sqrt(math.pi), -math.sqrt(math.pi / 2), id="D_B(-sqrt(pi))"),
        pytest.param(2 * math.sqrt(math.pi), math.sqrt(2 * math.pi), id="S_X"),
        pytest.param(2j * math.sqrt(math.pi), 1j * math.sqrt(2 * math.pi), id="S_Z"),
        pytest.param(math.sqrt(math.pi), math.sqrt(math.pi / 2), id="X_L"),
        pytest.param(1j * math.sqrt(math.pi), 1j * math.sqrt(math.pi / 2), id="Z_L"),
        pytest.param(1j * math.sqrt(math.pi) / 4, 1j * math.sqrt(math.pi / 32), id="eta=1 rotation"),
        pytest.param(-1j * math.sqrt(math.pi) / 4, -1j * math.sqrt(math.pi / 32), id="eta=-1 rotation"),
        pytest.param(0.5j * math.sqrt(math.pi) / 4, 0.5j * math.sqrt(math.pi / 32), id="eta=0.5"),
    ],
)
def test_source_displacement_table_is_locked(paper_label, expected_repo_label):
    """Every row of the handoff's source/repository table, to 2e-15."""

    got = paper_to_repo_displacement(paper_label)
    assert abs(got - expected_repo_label) <= TOLERANCE


def test_sqrt_pi_is_not_the_repository_split_label():
    """Guard the specific error the source lock exists to prevent.

    Passing the paper's sqrt(pi) straight into a repository constructor is a
    silent sqrt(2) error, so the two labels must be measurably different.
    """

    assert abs(math.sqrt(math.pi) - paper_to_repo_displacement(math.sqrt(math.pi))) > 0.36


def test_displacement_conversion_round_trips():
    for value in (0.0, 1.0, -2.5j, 0.7 - 1.3j, math.sqrt(math.pi)):
        assert abs(repo_to_paper_displacement(paper_to_repo_displacement(value)) - value) <= TOLERANCE


@pytest.mark.parametrize("bad", [complex("nan"), complex("inf"), 1j * float("inf")])
def test_displacement_conversion_rejects_nonfinite(bad):
    with pytest.raises(ValueError):
        paper_to_repo_displacement(bad)


def test_characteristic_beta_matches_the_repository_generator():
    """``D_R(alpha) = exp[i sqrt(2) Im(alpha) q - i sqrt(2) Re(alpha) p]``.

    Hence ``sqrt(2) (Im, -Re)``: at ``hbar=1`` the coherent label and the
    canonical translation differ by ``sqrt(2)``, which is exactly the factor
    this convention lock exists to keep visible.
    """

    root_two = math.sqrt(2.0)
    for alpha in (1.0 + 0.0j, 1.0j, 0.3 - 0.9j, math.sqrt(2 * math.pi) + 0.0j):
        beta_x, beta_p = characteristic_beta(alpha)
        assert beta_x == pytest.approx(root_two * alpha.imag, abs=TOLERANCE)
        assert beta_p == pytest.approx(-root_two * alpha.real, abs=TOLERANCE)


def test_stabilizer_and_logical_betas():
    """The GKP lattice at hbar=1: stabilizer shift ``2 sqrt(pi)``, logical ``sqrt(pi)``."""

    assert stabilizer_beta("X") == pytest.approx((0.0, -2 * math.sqrt(math.pi)), abs=TOLERANCE)
    assert stabilizer_beta("Z") == pytest.approx((2 * math.sqrt(math.pi), 0.0), abs=TOLERANCE)
    assert logical_beta("X") == pytest.approx((0.0, -math.sqrt(math.pi)), abs=TOLERANCE)
    assert logical_beta("Z") == pytest.approx((math.sqrt(math.pi), 0.0), abs=TOLERANCE)


@pytest.mark.parametrize("axis", ["x", "z", "X", "Z"])
def test_axis_is_case_insensitive(axis):
    assert stabilizer_beta(axis) is not None


@pytest.mark.parametrize("axis", ["Y", "q", "", "XZ"])
def test_unknown_axis_is_rejected(axis):
    with pytest.raises(ValueError):
        stabilizer_beta(axis)


def _state(*operations):
    circuit = HybridCircuit(wires=(ANCILLA, OSCILLATOR), operations=operations, name="probe")
    return ThetaReferenceBackend().execute(HybridProgram(circuit=circuit)).final_state


def test_characteristic_beta_reproduces_a_known_displacement_expectation():
    """Cross-check the beta map against an independent Gaussian expectation.

    ``D_R(alpha)|0> = |alpha>`` and ``<0|alpha> = exp(-|alpha|^2/2)``, so the
    vacuum has ``<D_R(alpha)> = exp(-|alpha|^2/2)``.  This ties the beta
    convention to closed-form algebra rather than to another repository
    function.
    """

    state = _state(displacement(OSCILLATOR, 0.0, 0.0))
    for alpha in (0.4 + 0.0j, 0.7j, 0.3 - 0.5j):
        got = state.characteristic(characteristic_beta(alpha), normalize=True)
        assert got == pytest.approx(math.exp(-0.5 * abs(alpha) ** 2), abs=1e-12)


def test_characteristic_beta_carries_the_displacement_phase():
    """A mean displacement must show up as ``exp(i beta . d)``, not be dropped.

    This is the off-axis check that a sign error in ``(Im, -Re)`` would break:
    displacing along ``q`` phases the ``Z`` stabilizer and vice versa.
    """

    shift = 0.31
    state = _state(squeeze(OSCILLATOR, -math.log(0.3)), displacement(OSCILLATOR, shift, 0.0))
    got = state.characteristic(stabilizer_beta("Z"), normalize=True)
    want = math.exp(-math.pi * 0.3**2) * np.exp(2.0j * math.sqrt(math.pi) * shift)
    assert got == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("delta", [0.3, 0.5, 0.8, 1.0])
def test_squeezed_vacuum_effective_squeezing_matches_the_analytic_value(delta):
    """``squeeze(r=-ln Delta)`` must give ``Delta_Z=Delta`` and ``Delta_X=1/Delta``."""

    state = _state(squeeze(OSCILLATOR, -math.log(delta)))
    assert effective_gkp_squeezing(state, "Z").delta == pytest.approx(delta, abs=1e-9)
    assert effective_gkp_squeezing(state, "X").delta == pytest.approx(1.0 / delta, abs=1e-9)


def test_vacuum_is_isotropic_at_delta_one():
    state = _state(squeeze(OSCILLATOR, 0.0))
    assert effective_gkp_squeezing(state, "X").delta == pytest.approx(1.0, abs=1e-12)
    assert effective_gkp_squeezing(state, "Z").delta == pytest.approx(1.0, abs=1e-12)


def test_result_reports_its_convention_provenance():
    state = _state(squeeze(OSCILLATOR, -math.log(0.3)))
    record = effective_gkp_squeezing(state, "Z").as_dict()
    assert record["axis"] == "Z"
    assert record["beta_qqpp"] == pytest.approx([2 * math.sqrt(math.pi), 0.0], abs=TOLERANCE)
    assert record["paper_label"] == pytest.approx([0.0, 2 * math.sqrt(math.pi)], abs=TOLERANCE)
    assert record["repo_label"] == pytest.approx([0.0, math.sqrt(2 * math.pi)], abs=TOLERANCE)
    assert "[q,p]=i" in record["source_convention"]
    # The repository is now on the same hbar=1 footing as the source; only the
    # displacement label differs, and the record must say so.
    assert "[q,p]=i" in record["repository_convention"]
    assert "qqpp" in record["repository_convention"]


def test_delta_from_expectation_inverts_the_source_formula():
    for delta in (0.1, 0.3, 1.0, 3.33):
        expectation = math.exp(-math.pi * delta**2)
        assert delta_from_expectation(expectation) == pytest.approx(delta, abs=1e-12)


def test_delta_from_expectation_rejects_unphysical_magnitude():
    with pytest.raises(ValueError, match="exceeds one"):
        delta_from_expectation(1.5)


def test_delta_from_expectation_rejects_a_vanishing_expectation():
    with pytest.raises(ZeroDivisionError):
        delta_from_expectation(0.0)


def test_perfect_stabilizer_gives_zero_squeezing():
    assert delta_from_expectation(1.0) == 0.0


def test_imaginary_residue_is_validated():
    """A displaced state has a genuinely complex <S_Z>; the guard must fire.

    The Z axis is used deliberately.  At Delta=0.3 the state has
    ``|<S_X>| ~ exp(-pi/0.09) ~ 7e-16``, so *any* phase on it leaves an
    imaginary part near 1e-16 and no absolute residue tolerance could see it.
    ``|<S_Z>| ~ 0.75`` is well above that floor, which is what makes the
    residue an informative witness rather than a floor artefact.
    """

    state = _state(squeeze(OSCILLATOR, -math.log(0.3)), displacement(OSCILLATOR, 0.31, 0.0))
    with pytest.raises(ArithmeticError, match="imaginary residue"):
        effective_gkp_squeezing(state, "Z")

    # ...and must be defeatable when a complex expectation is expected.
    result = effective_gkp_squeezing(state, "Z", imaginary_tolerance=None)
    assert result.imaginary_residue > 1e-9
    assert math.isfinite(result.delta)


def test_imaginary_residue_guard_cannot_see_an_underflowed_stabilizer():
    """Record the limitation rather than let it look like a passing check.

    ``<S_X>`` at Delta=0.3 sits at the double-precision floor, so the residue
    guard is vacuous there.  Anyone relying on it for the X axis of a strongly
    squeezed state should know it is the magnitude, not the guard, doing the
    work.
    """

    state = _state(squeeze(OSCILLATOR, -math.log(0.3)), displacement(OSCILLATOR, 0.0, 0.31))
    result = effective_gkp_squeezing(state, "X", imaginary_tolerance=None)
    assert abs(result.expectation) < 1e-14
    assert result.imaginary_residue < 1e-9  # not a passing physics check, a floor


def test_effective_squeezing_accepts_a_traced_mixture():
    """The observable must work on OscillatorThetaMixture, not just the ket."""

    state = _state(
        squeeze(OSCILLATOR, -math.log(0.3)),
        hadamard(ANCILLA),
    )
    mixture = state.trace_qubits()
    assert effective_gkp_squeezing(mixture, "Z").delta == pytest.approx(0.3, abs=1e-9)
