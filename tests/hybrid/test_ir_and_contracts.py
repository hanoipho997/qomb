from __future__ import annotations

import numpy as np
import pytest

from qomb.hybrid import (
    AffineGaussian,
    Availability,
    BackendProfile,
    ExecutionPolicy,
    Guarantee,
    HomodyneDensity,
    HybridCircuit,
    HybridProgram,
    ModularHomodyne,
    OpaqueOperation,
    OperationCapability,
    SourceRef,
    mode,
    qubit,
)


def test_wire_labels_cannot_change_kind() -> None:
    with pytest.raises(ValueError, match="wire labels must be unique"):
        HybridCircuit(wires=(qubit("shared"), mode("shared")))


def test_circuit_rejects_undeclared_operation_wire() -> None:
    declared = mode("declared")
    missing = mode("missing")
    op = AffineGaussian(np.eye(2), np.zeros(2), (missing,))
    with pytest.raises(ValueError, match="undeclared wire"):
        HybridCircuit(wires=(declared,), operations=(op,))


def test_affine_gaussian_rejects_non_symplectic_matrix() -> None:
    with pytest.raises(ValueError, match="not symplectic"):
        AffineGaussian(2.0 * np.eye(2), np.zeros(2), (mode("m"),))


def test_opaque_operation_is_preserved_and_fails_closed() -> None:
    q = qubit("q")
    op = OpaqueOperation(
        "SNAP",
        (q,),
        parameters=(("phases", (0.0, 1.0)),),
        source=SourceRef("hybridlane", version="0.8.0"),
    )
    program = HybridProgram(HybridCircuit((q,), (op,)))
    report = BackendProfile("empty", ()).analyze(program)
    assert report.first_blocker is not None
    assert report.first_blocker.operation is op
    assert not report.executable


def test_guarantee_and_availability_are_independent() -> None:
    m = mode("m")
    op = AffineGaussian(np.eye(2), np.zeros(2), (m,))
    program = HybridProgram(HybridCircuit((m,), (op,)))
    profile = BackendProfile(
        "planned",
        (
            OperationCapability(
                "affine_gaussian",
                Guarantee.EXACT,
                Availability.NOT_IMPLEMENTED,
                "mathematics is exact but executor is absent",
            ),
        ),
    )
    report = profile.analyze(program)
    assert report.entries[0].capability.guarantee is Guarantee.EXACT
    assert report.entries[0].capability.availability is Availability.NOT_IMPLEMENTED
    assert not report.executable


def test_dense_fallback_requires_explicit_policy() -> None:
    m = mode("m")
    op = AffineGaussian(np.eye(2), np.zeros(2), (m,))
    program = HybridProgram(HybridCircuit((m,), (op,)))
    profile = BackendProfile(
        "dense",
        (
            OperationCapability(
                "affine_gaussian",
                Guarantee.DENSE_FALLBACK,
                Availability.AVAILABLE,
            ),
        ),
    )
    assert not profile.analyze(program).executable
    assert profile.analyze(program, ExecutionPolicy(allow_dense_fallback=True)).executable


def test_homodyne_requests_validate_physical_query_grids() -> None:
    oscillator = mode("osc")
    with pytest.raises(ValueError, match="strictly increasing"):
        HomodyneDensity(oscillator, np.array([0.0, -1.0]))
    with pytest.raises(ValueError, match="at least two"):
        HomodyneDensity(oscillator, np.array([0.0]))
    with pytest.raises(ValueError, match="angle must be finite"):
        HomodyneDensity(oscillator, np.array([-1.0, 1.0]), angle=np.nan)


def test_modular_homodyne_exposes_convergence_controls() -> None:
    oscillator = mode("osc")
    request = ModularHomodyne(
        oscillator,
        period=2.0,
        harmonic_cutoff=8,
        grid_points=64,
    )
    assert request.harmonic_cutoff == 8
    assert request.grid_points == 64
    with pytest.raises(ValueError, match=r"2\*harmonic_cutoff\+1"):
        ModularHomodyne(
            oscillator,
            period=2.0,
            harmonic_cutoff=8,
            grid_points=16,
        )
