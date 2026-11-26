"""Conformance tests for the ``HybridBackend`` protocol.

The tests run against the reference implementation and can be applied to
additional backends.

It deliberately does **not** assert exactness: a truncating backend will
legitimately report ``CERTIFIED_APPROXIMATION``.  What it asserts is the
contract that holds regardless of how a backend computes:

* the protocol shape;
* fail-closed behaviour on unsupported operations;
* a certificate that names its guarantee *and its scope*;
* transactional state injection with validated wire order;
* the forward-looking rule that a backend must not truncate without a declared
  budget.

"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    ExecutionPolicy,
    Guarantee,
    HybridCircuit,
    HybridProgram,
    OpaqueOperation,
    SparseThetaKet,
    UnsupportedProgramError,
    hadamard,
    mode,
    qubit,
    z_conditioned_displacement,
)
from qomb.hybrid.backends.theta_reference import ThetaReferenceBackend

ANCILLA = qubit("anc")
OSC = mode("osc")

#: Every backend claiming to implement the hybrid protocol.  A future
#: CV-Gram-TT or DV-MPS backend is added here, and must pass unchanged.
BACKEND_FACTORIES = [pytest.param(ThetaReferenceBackend, id="theta-reference")]


@pytest.fixture(params=BACKEND_FACTORIES)
def backend(request):
    return request.param()


def _simple_program() -> HybridProgram:
    return HybridProgram(
        circuit=HybridCircuit(
            wires=(ANCILLA, OSC),
            operations=(
                hadamard(ANCILLA),
                z_conditioned_displacement(ANCILLA, OSC, 1.0),
                hadamard(ANCILLA),
            ),
        )
    )


def _opaque_program() -> HybridProgram:
    return HybridProgram(
        circuit=HybridCircuit(
            wires=(ANCILLA, OSC),
            operations=(OpaqueOperation("kerr", (OSC,)),),
        )
    )


# --------------------------------------------------------------------------
# Protocol shape (spec section 4.4)
# --------------------------------------------------------------------------


def test_backend_declares_a_name(backend):
    assert isinstance(backend.name, str) and backend.name


@pytest.mark.parametrize("method", ["capabilities", "execute", "execute_from_state"])
def test_backend_implements_the_protocol_surface(backend, method):
    """``execute_from_state`` is promoted into the protocol by the LP4 spec."""

    assert callable(getattr(backend, method, None)), f"{method} missing"


def test_capabilities_returns_a_report_naming_the_backend(backend):
    report = backend.capabilities(_simple_program())
    assert report.backend == backend.name
    assert len(report.entries) == 3
    assert report.executable is True
    assert report.first_blocker is None


def test_capabilities_accepts_an_explicit_policy(backend):
    report = backend.capabilities(_simple_program(), ExecutionPolicy())
    assert report.executable is True


# --------------------------------------------------------------------------
# Fail closed (spec section 4.1: never invent, never degrade silently)
# --------------------------------------------------------------------------


def test_unsupported_operation_is_reported_not_executed(backend):
    report = backend.capabilities(_opaque_program())
    assert report.executable is False
    blocker = report.first_blocker
    assert blocker is not None
    assert blocker.capability.guarantee is Guarantee.UNSUPPORTED
    assert blocker.capability.reason


def test_executing_an_unsupported_program_raises(backend):
    with pytest.raises(UnsupportedProgramError):
        backend.execute(_opaque_program())


def test_unsupported_error_identifies_the_blocking_operation(backend):
    try:
        backend.execute(_opaque_program())
    except UnsupportedProgramError as error:
        assert "kerr" in str(error)
        assert error.report.first_blocker is not None
    else:  # pragma: no cover
        pytest.fail("expected UnsupportedProgramError")


# --------------------------------------------------------------------------
# The certificate (spec section 4.5)
# --------------------------------------------------------------------------


def test_result_carries_a_certificate_and_a_cost(backend):
    result = backend.execute(_simple_program())
    assert result.backend == backend.name
    assert result.certificate is not None
    assert result.cost is not None


def test_certificate_names_a_valid_guarantee(backend):
    certificate = backend.execute(_simple_program()).certificate
    assert "guarantee" in certificate
    # Must be a Guarantee value, not free-form prose.
    assert certificate["guarantee"] in {item.value for item in Guarantee}


def test_certificate_scopes_its_guarantee(backend):
    """A global label must not silently cover finite-grid or truncated requests.

    ``ThetaReferenceBackend`` reports ``guarantee_scope="operations"`` precisely
    so its ``exact`` label cannot be read as covering ``observables.wigner``,
    which is a ``CERTIFIED_APPROXIMATION``.
    """

    certificate = backend.execute(_simple_program()).certificate
    assert "guarantee_scope" in certificate
    assert certificate["guarantee_scope"] in {"operations", "operations+requests"}


def test_an_exact_guarantee_must_not_claim_approximate_pruning(backend):
    certificate = backend.execute(_simple_program()).certificate
    if certificate["guarantee"] == Guarantee.EXACT.value:
        assert certificate.get("no_approximate_pruning") is True


def test_certificate_records_the_initial_state_provenance(backend):
    assert backend.execute(_simple_program()).certificate["initial_state"] == "vacuum"


# --------------------------------------------------------------------------
# State injection (spec section 4.4: accepts_state / transactionality)
# --------------------------------------------------------------------------


def _injected_state() -> SparseThetaKet:
    return SparseThetaKet.vacuum(1, (OSC,), qubit_wires=(ANCILLA,))


def test_execute_from_state_is_transactional(backend):
    """The caller's state must be neither mutated nor aliased."""

    initial = _injected_state()
    probes = np.array([[0.0, 0.0], [0.3, -0.2], [1.0, 1.0]], dtype=float)
    before = initial.characteristic_many(probes, normalize=True)

    result = backend.execute_from_state(_simple_program(), initial)

    after = initial.characteristic_many(probes, normalize=True)
    np.testing.assert_allclose(before, after, atol=0.0)
    assert result.final_state is not initial
    assert result.certificate["initial_state"] == "injected"


def test_execute_from_state_validates_wire_order(backend):
    """Wire order is load-bearing and must be checked, not assumed."""

    first, second = qubit("q0"), qubit("q1")
    program = HybridProgram(
        circuit=HybridCircuit(wires=(first, second, OSC), operations=(hadamard(first),))
    )
    wrong_order = SparseThetaKet.vacuum(2, (OSC,), qubit_wires=(second, first))
    with pytest.raises(ValueError, match="must match"):
        backend.execute_from_state(program, wrong_order)


def test_execute_from_state_rejects_a_foreign_state_type(backend):
    with pytest.raises(TypeError):
        backend.execute_from_state(_simple_program(), object())


def test_execute_from_state_still_fails_closed(backend):
    """Injection must not bypass capability analysis."""

    with pytest.raises(UnsupportedProgramError):
        backend.execute_from_state(_opaque_program(), _injected_state())


# --------------------------------------------------------------------------
# Truncation must be declared (spec sections 4.1-4.2)
# --------------------------------------------------------------------------


def test_default_policy_does_not_admit_reduced_or_dense_fallback(backend):
    """The default route can never silently land on an approximation.

    ``ExecutionPolicy`` defaults gate ``REDUCED_MODEL`` and ``DENSE_FALLBACK``
    off.  The LP4 spec extends the same rule to truncation: with no declared
    budget, a backend must be exact or refuse.
    """

    policy = ExecutionPolicy()
    assert policy.allow_dense_fallback is False
    assert policy.allow_reduced_model is False
    # Forward-looking: once ExecutionPolicy.truncation lands, its default must
    # remain "no budget declared" so that exact-or-refuse stays the default.
    assert getattr(policy, "truncation", None) is None


def test_a_backend_reporting_exact_operations_declares_no_truncation(backend):
    """An exact backend must not carry a truncation certificate."""

    certificate = backend.execute(_simple_program()).certificate
    if certificate["guarantee"] == Guarantee.EXACT.value:
        assert certificate.get("truncation") in (None, {})


# --------------------------------------------------------------------------
# Does the proposed contract fit the certified approximation that exists?
# --------------------------------------------------------------------------
#
# The LP4 spec's TruncationCertificate is designed against observables.wigner,
# the repository's one working certified approximation.  A first draft of the
# spec was falsified by exactly this check (it assumed a single error axis and a
# tensor-train-specific budget), so the check is kept as a test rather than as a
# memory.  These assert the SHAPE the spec requires, against the module as it
# stands today; they must keep passing through the step-2 retrofit.


def _wigner_diagnostics(**overrides):
    from qomb.hybrid.measurements import projective_measurement
    from qomb.hybrid.observables import wigner_grid

    state = SparseThetaKet.vacuum(1, (OSC,), qubit_wires=(ANCILLA,))
    state.apply_qubit_unitary(hadamard(ANCILLA))
    state.apply_z_controlled_gaussian(z_conditioned_displacement(ANCILLA, OSC, 2.0))
    state.apply_qubit_unitary(hadamard(ANCILLA))
    branch = projective_measurement(state, (ANCILLA,), bases=("Z",))[0]
    # Both radii are beta-space lengths, so they carry the sqrt(2) of the
    # canonical hbar=1 convention; the alpha=2 cat's interference ring sits at
    # |beta|=2 sqrt(2)|alpha|, and a bare 12.0 would truncate it.
    root_two = math.sqrt(2.0)
    settings = {
        "characteristic_cutoff": 12.0 * root_two,
        "characteristic_spacing": 0.25 * root_two,
        "grid_points": 256,
        "report_box": 6.0,
    }
    settings.update(overrides)
    return wigner_grid(branch.normalized_state(), **settings)


#: The spec's ErrorAxis mapping for observables.wigner: one axis per independent
#: knob, each with BOTH a measured witness and a refinement delta.
WIGNER_ERROR_AXES = {
    "truncation": {
        "knob": "characteristic_cutoff",
        "witness": "characteristic_boundary_max_modulus",
        "refined_value": "convergence_reduced_cutoff",
        "refinement_delta": "convergence_cutoff_max_delta",
    },
    "aliasing": {
        "knob": "characteristic_spacing",
        "witness": "wigner_box_edge_max_modulus",
        "refined_value": "convergence_doubled_spacing",
        "refinement_delta": "convergence_spacing_max_delta",
    },
}


def test_the_existing_certified_approximation_reports_every_required_axis_field():
    """Each independent knob carries a measured witness AND a refinement delta."""

    diagnostics = _wigner_diagnostics().diagnostics
    for axis, fields in WIGNER_ERROR_AXES.items():
        for role, key in fields.items():
            assert key in diagnostics, f"axis {axis!r} has no {role}: {key!r} missing"
            if role in ("witness", "refinement_delta"):
                assert isinstance(diagnostics[key], float), f"{key} must be measured"


def test_the_existing_certified_approximation_reports_physicality_residues():
    diagnostics = _wigner_diagnostics().diagnostics
    for key in (
        "integrated_mass_error",
        "max_imaginary_residue",
        "characteristic_conjugate_symmetry_residue",
    ):
        assert key in diagnostics, f"physicality residue {key!r} missing"


def test_a_certified_approximation_is_never_labelled_exact():
    assert _wigner_diagnostics().guarantee is Guarantee.CERTIFIED_APPROXIMATION


def test_the_two_error_axes_are_genuinely_independent():
    """The reason the spec forbids collapsing axes into one residual.

    At ``dbeta=0.5 sqrt(2)`` the Wigner error is aliasing-limited and pinned
    regardless of the cutoff: the *truncation* witness goes to ~zero while the
    real error is ~1e-3.  A single combined residual would report success.  Only
    the separate aliasing witness diagnoses it.

    The step carries the convention's sqrt(2) like every other beta-space
    length: the box is ``pi/dbeta``, so leaving it at a bare 0.5 would widen the
    box relative to the state and stop it aliasing at all.
    """

    aliased = _wigner_diagnostics(
        characteristic_spacing=0.5 * math.sqrt(2.0), grid_points=128
    ).diagnostics
    clean = _wigner_diagnostics().diagnostics

    # Same cutoff => the truncation witness is tiny in BOTH cases ...
    assert aliased["characteristic_boundary_max_modulus"] < 1e-12
    assert clean["characteristic_boundary_max_modulus"] < 1e-12
    # ... yet the aliasing witness separates them by orders of magnitude.
    assert aliased["wigner_box_edge_max_modulus"] > 1e-4
    assert clean["wigner_box_edge_max_modulus"] < 1e-12
