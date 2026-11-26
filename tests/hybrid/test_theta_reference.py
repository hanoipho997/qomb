from __future__ import annotations

import numpy as np

from qomb.hybrid import (
    Characteristic,
    HomodyneDensity,
    HybridCircuit,
    HybridProgram,
    ModularHomodyne,
    SparseThetaLimits,
    SparseThetaResourceError,
    mode,
)
from qomb.hybrid.backends import ThetaReferenceBackend
from qomb.hybrid.operations import displacement, squeeze
from qomb.hybrid.papers.bjerrum2025 import Bjerrum2025Parameters, build_ideal_program
from qomb.wrapped_marginals import WrappedMarginal


def test_theta_reference_executes_cv_only_affine_smoke() -> None:
    m = mode("m")
    circuit = HybridCircuit(
        (m,),
        (
            squeeze(m, 0.2),
            displacement(m, 0.25, -0.5),
        ),
    )
    program = HybridProgram(circuit, (Characteristic((m,), (0.0, 0.0)),))
    result = ThetaReferenceBackend().execute(program)
    assert np.isclose(result.values[0], 1.0 + 0.0j)
    assert result.cost["num_affine_operations"] == 2
    assert result.final_state.num_modes == 1


def test_theta_reference_executes_bjerrum_n3_through_ideal_unitary_circuit() -> None:
    program = build_ideal_program(Bjerrum2025Parameters(3, 3.2))
    backend = ThetaReferenceBackend()
    report = backend.capabilities(program)
    assert report.executable
    assert report.first_blocker is None

    result = backend.execute(program)
    assert np.isclose(result.final_state.norm(), 1.0, atol=2e-12)
    assert result.cost["active_bitstrings"] == tuple(range(8))
    assert result.cost["theta_components"] == 256
    assert result.certificate["no_approximate_pruning"] is True


def test_bjerrum_n3_executes_coherent_homodyne_and_modular_queries() -> None:
    base = build_ideal_program(Bjerrum2025Parameters(3, 3.2))
    oscillator = base.circuit.modes[0]
    points = np.linspace(-12.0, 12.0, 33)
    program = HybridProgram(
        base.circuit,
        (
            HomodyneDensity(oscillator, points, angle=0.0),
            ModularHomodyne(
                oscillator,
                period=2.0 * np.sqrt(np.pi),
                angle=0.0,
                harmonic_cutoff=2,
                grid_points=32,
            ),
        ),
    )
    result = ThetaReferenceBackend().execute(program)
    homodyne, modular = result.values
    diagnostics = result.certificate["request_diagnostics"]

    assert np.all(np.isfinite(homodyne))
    assert np.min(homodyne) >= 0.0
    assert diagnostics[0]["pair_contractions"] == 8192
    assert diagnostics[0]["normalization_source"] == "exact_joint_norm"
    assert isinstance(modular, WrappedMarginal)
    assert abs(modular.normalization - 1.0) < 2e-12
    assert modular.stats["clip_negative"] is False
    assert modular.stats["characteristic_batch"]["normalization"] is not None
    assert len(result.final_state.telemetry) == len(base.circuit.operations) + 1


def test_modular_query_resource_limit_fails_before_reconstruction() -> None:
    oscillator = mode("osc")
    program = HybridProgram(
        HybridCircuit((oscillator,)),
        (
            ModularHomodyne(
                oscillator,
                period=2.0,
                harmonic_cutoff=3,
                grid_points=16,
            ),
        ),
    )
    backend = ThetaReferenceBackend(
        limits=SparseThetaLimits(max_query_work_units=20)
    )
    with np.testing.assert_raises_regex(
        SparseThetaResourceError,
        "query_work_units=119",
    ):
        backend.execute(program)
