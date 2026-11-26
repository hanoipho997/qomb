"""The clean ``qomb.hybrid`` package facade (WP1/WP5).

The repository-root facade is deliberately untouched by this work package; the
hybrid subpackage must be importable and complete on its own.
"""

from __future__ import annotations

import importlib

import pytest

import qomb.hybrid as hybrid

PHASE_SPACE_ISA_CONSTRUCTORS = (
    "z_conditioned_displacement",
    "computational_conditional_displacement",
    "qubit_rotation",
    "beamsplitter",
)

MEASUREMENT_SURFACE = (
    "projective_measurement",
    "postselect_qubits",
    "pauli_eigenvector",
    "pauli_basis_ket",
    "MeasurementBranch",
)

OBSERVABLE_SURFACE = ("wigner_grid", "WignerGridResult", "WignerDiscretization")


@pytest.mark.parametrize(
    "name", PHASE_SPACE_ISA_CONSTRUCTORS + MEASUREMENT_SURFACE + OBSERVABLE_SURFACE
)
def test_new_surfaces_are_exported(name):
    assert hasattr(hybrid, name), f"{name} is missing from the qomb.hybrid facade"
    assert name in hybrid.__all__, f"{name} is missing from qomb.hybrid.__all__"


def test_all_is_sorted_and_unique():
    assert hybrid.__all__ == sorted(hybrid.__all__)
    assert len(hybrid.__all__) == len(set(hybrid.__all__))


def test_every_exported_name_resolves():
    for name in hybrid.__all__:
        assert hasattr(hybrid, name), f"__all__ advertises {name!r} but it is absent"


def test_facade_does_not_require_optional_backends():
    """No HybridLane, PennyLane, Torch, Qiskit, or CUDA import at module load."""

    import sys

    module = importlib.reload(hybrid)
    assert module is not None
    for forbidden in ("pennylane", "hybridlane", "torch", "qiskit", "bosonic_qiskit"):
        assert forbidden not in sys.modules, (
            f"importing qomb.hybrid pulled in {forbidden!r}"
        )


def test_paper_module_is_importable_and_exposes_the_contract():
    module = importlib.import_module("qomb.hybrid.papers.liu2026_fig27")
    assert module.ADOPTED_ALPHA == 2.0
    assert module.FIG27_SOURCE.version == "arXiv:2407.10381v3"
    for name in ("build_fig27_circuit", "run_fig27", "analytic_probability", "probe_set"):
        assert hasattr(module, name)


def test_referee_module_is_importable_without_relative_imports():
    """The oracle must load standalone.

    Both external referee scripts load ``referees/cat_wigner.py`` by file path
    from inside an isolated environment that has no GKPTheta install, so it
    must not acquire relative imports.
    """

    import pathlib

    source = (
        pathlib.Path(hybrid.__file__).parent / "referees" / "cat_wigner.py"
    ).read_text()
    for line in source.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("from .."), f"relative import found: {stripped}"
        assert not stripped.startswith("from ."), f"relative import found: {stripped}"
