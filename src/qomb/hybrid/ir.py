"""Dependency-free canonical IR for hybrid qubit--oscillator programs.

The IR deliberately represents Gaussian mode operations by affine Heisenberg
data ``r -> S r + d``.  This avoids carrying backend-specific gate names and
half-angle conventions into the simulator.  Unknown operations are retained
as :class:`OpaqueOperation` and must fail closed at capability analysis.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Protocol, TypeAlias

import numpy as np

from ..conventions import symplectic_error
from .conventions import GKPTHETA_CONVENTION, PhaseSpaceConvention


class WireKind(str, Enum):
    QUBIT = "qubit"
    MODE = "mode"


@dataclass(frozen=True, order=True)
class Wire:
    """A typed circuit wire with a stable user-facing label."""

    label: Hashable
    kind: WireKind

    def __post_init__(self) -> None:
        try:
            hash(self.label)
        except TypeError as exc:
            raise TypeError("wire labels must be hashable.") from exc


def qubit(label: Hashable) -> Wire:
    return Wire(label=label, kind=WireKind.QUBIT)


def mode(label: Hashable) -> Wire:
    return Wire(label=label, kind=WireKind.MODE)


@dataclass(frozen=True)
class SourceRef:
    """Provenance retained through adapter lowering."""

    name: str
    detail: str = ""
    version: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("source name must be non-empty.")


def _readonly_array(value: Any, *, dtype: Any) -> np.ndarray:
    out = np.array(value, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _symplectic_error(matrix: np.ndarray) -> float:
    """Return the canonical qqpp symplectic residual."""

    return symplectic_error(matrix)


@dataclass(frozen=True, eq=False)
class AffineGaussian:
    """Canonical qqpp Gaussian operation ``r -> S r + d`` on mode targets.

    For multiple targets, local rows/columns are ordered
    ``(q_target0, ..., q_targetN, p_target0, ..., p_targetN)``.
    """

    matrix: np.ndarray
    displacement: np.ndarray
    targets: tuple[Wire, ...]
    source: SourceRef = field(default_factory=lambda: SourceRef("canonical-affine"))

    def __post_init__(self) -> None:
        targets = tuple(self.targets)
        if not targets or any(w.kind is not WireKind.MODE for w in targets):
            raise ValueError("AffineGaussian targets must be one or more mode wires.")
        if len(set(targets)) != len(targets):
            raise ValueError("AffineGaussian targets must be distinct.")
        matrix = _readonly_array(self.matrix, dtype=float)
        displacement = _readonly_array(self.displacement, dtype=float)
        expected = 2 * len(targets)
        if matrix.shape != (expected, expected):
            raise ValueError(f"Gaussian matrix must have shape {(expected, expected)}, got {matrix.shape}.")
        if displacement.shape != (expected,):
            raise ValueError(f"Gaussian displacement must have shape {(expected,)}, got {displacement.shape}.")
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(displacement)):
            raise ValueError("Gaussian affine data must be finite.")
        err = _symplectic_error(matrix)
        if err > 1e-10:
            raise ValueError(f"Gaussian matrix is not symplectic in qqpp ordering: error={err:.3e}.")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "displacement", displacement)

    @property
    def wires(self) -> tuple[Wire, ...]:
        return self.targets

    @classmethod
    def identity(cls, targets: tuple[Wire, ...], *, source: SourceRef | None = None) -> AffineGaussian:
        n = len(targets)
        return cls(
            np.eye(2 * n),
            np.zeros(2 * n),
            targets,
            source=source or SourceRef("identity"),
        )


@dataclass(frozen=True, eq=False)
class QubitUnitary:
    """Exact unitary on ordered qubit targets.

    Dense matrices are intended for small correctness circuits.  Scalable
    frontends may preserve a gate decomposition as opaque/source metadata and
    lower it into an MPS backend later.
    """

    matrix: np.ndarray
    targets: tuple[Wire, ...]
    source: SourceRef = field(default_factory=lambda: SourceRef("qubit-unitary"))

    def __post_init__(self) -> None:
        targets = tuple(self.targets)
        if not targets or any(w.kind is not WireKind.QUBIT for w in targets):
            raise ValueError("QubitUnitary targets must be one or more qubit wires.")
        if len(set(targets)) != len(targets):
            raise ValueError("QubitUnitary targets must be distinct.")
        matrix = _readonly_array(self.matrix, dtype=complex)
        dim = 1 << len(targets)
        if matrix.shape != (dim, dim):
            raise ValueError(f"qubit unitary must have shape {(dim, dim)}, got {matrix.shape}.")
        err = float(np.max(np.abs(matrix.conj().T @ matrix - np.eye(dim))))
        if err > 1e-10:
            raise ValueError(f"qubit matrix is not unitary: error={err:.3e}.")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "matrix", matrix)

    @property
    def wires(self) -> tuple[Wire, ...]:
        return self.targets


@dataclass(frozen=True)
class ZControlledGaussian:
    """Gaussian branches conditioned on a product of control-qubit Z values.

    ``plus`` applies to product-Z eigenvalue ``+1`` and ``minus`` to ``-1``.
    The first implementation target uses one control; the product-Z form also
    matches HybridLane's generic conditioned-operation semantics.
    """

    controls: tuple[Wire, ...]
    plus: AffineGaussian
    minus: AffineGaussian
    source: SourceRef = field(default_factory=lambda: SourceRef("z-controlled-gaussian"))

    def __post_init__(self) -> None:
        controls = tuple(self.controls)
        if not controls or any(w.kind is not WireKind.QUBIT for w in controls):
            raise ValueError("ZControlledGaussian controls must be one or more qubit wires.")
        if len(set(controls)) != len(controls):
            raise ValueError("ZControlledGaussian controls must be distinct.")
        if self.plus.targets != self.minus.targets:
            raise ValueError("plus and minus Gaussian branches must have identical mode targets.")
        object.__setattr__(self, "controls", controls)

    @property
    def targets(self) -> tuple[Wire, ...]:
        return self.plus.targets

    @property
    def wires(self) -> tuple[Wire, ...]:
        return self.controls + self.targets


@dataclass(frozen=True)
class OpaqueOperation:
    """A preserved operation with no canonical lowering yet."""

    name: str
    targets: tuple[Wire, ...]
    parameters: tuple[tuple[str, Any], ...] = ()
    source: SourceRef = field(default_factory=lambda: SourceRef("opaque"))

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("opaque operation name must be non-empty.")
        targets = tuple(self.targets)
        if len(set(targets)) != len(targets):
            raise ValueError("opaque operation targets must be distinct.")
        names = [str(name) for name, _ in self.parameters]
        if len(set(names)) != len(names):
            raise ValueError("opaque operation parameter names must be unique.")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "parameters", tuple(self.parameters))

    @property
    def wires(self) -> tuple[Wire, ...]:
        return self.targets


Operation: TypeAlias = AffineGaussian | QubitUnitary | ZControlledGaussian | OpaqueOperation


def operation_key(op: Operation) -> str:
    if isinstance(op, AffineGaussian):
        return "affine_gaussian"
    if isinstance(op, QubitUnitary):
        return "qubit_unitary"
    if isinstance(op, ZControlledGaussian):
        return "z_controlled_gaussian"
    return f"opaque:{op.name}"


@dataclass(frozen=True)
class HybridCircuit:
    """An immutable typed circuit with implicit ``|0>``/vacuum initialization."""

    wires: tuple[Wire, ...]
    operations: tuple[Operation, ...] = ()
    convention: PhaseSpaceConvention = GKPTHETA_CONVENTION
    name: str = ""
    metadata: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        wires = tuple(self.wires)
        operations = tuple(self.operations)
        if self.convention != GKPTHETA_CONVENTION:
            raise ValueError(
                "HybridCircuit accepts only canonical hbar=1 qqpp IR data. "
                "Convert an external convention through an explicit adapter before construction."
            )
        labels = [w.label for w in wires]
        if len(set(labels)) != len(labels):
            raise ValueError("wire labels must be unique even across wire kinds.")
        declared = {w.label: w for w in wires}
        for index, op in enumerate(operations):
            for op_wire in op.wires:
                if op_wire.label not in declared:
                    raise ValueError(f"operation {index} references undeclared wire {op_wire.label!r}.")
                if declared[op_wire.label] != op_wire:
                    raise ValueError(f"operation {index} changes the kind of wire {op_wire.label!r}.")
        object.__setattr__(self, "wires", wires)
        object.__setattr__(self, "operations", operations)
        object.__setattr__(self, "metadata", tuple(self.metadata))

    @property
    def qubits(self) -> tuple[Wire, ...]:
        return tuple(w for w in self.wires if w.kind is WireKind.QUBIT)

    @property
    def modes(self) -> tuple[Wire, ...]:
        return tuple(w for w in self.wires if w.kind is WireKind.MODE)

    def append(self, op: Operation) -> HybridCircuit:
        return replace(self, operations=self.operations + (op,))

    def extend(self, ops: tuple[Operation, ...]) -> HybridCircuit:
        return replace(self, operations=self.operations + tuple(ops))


class Request(Protocol):
    @property
    def wires(self) -> tuple[Wire, ...]: ...


@dataclass(frozen=True)
class QubitProbabilities:
    targets: tuple[Wire, ...]

    def __post_init__(self) -> None:
        if any(w.kind is not WireKind.QUBIT for w in self.targets):
            raise ValueError("QubitProbabilities targets must be qubits.")

    @property
    def wires(self) -> tuple[Wire, ...]:
        return tuple(self.targets)


@dataclass(frozen=True)
class Characteristic:
    targets: tuple[Wire, ...]
    beta_qqpp: tuple[float, ...]

    def __post_init__(self) -> None:
        if any(w.kind is not WireKind.MODE for w in self.targets):
            raise ValueError("Characteristic targets must be modes.")
        beta = tuple(float(value) for value in self.beta_qqpp)
        if len(beta) != 2 * len(self.targets):
            raise ValueError("Characteristic beta must contain two coordinates per target mode.")
        if not np.all(np.isfinite(beta)):
            raise ValueError("Characteristic beta must contain finite canonical qqpp values.")
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "beta_qqpp", beta)

    @classmethod
    def from_xpxp_hbar2(
        cls,
        targets: tuple[Wire, ...],
        beta_xpxp_hbar2: tuple[float, ...],
    ) -> Characteristic:
        """Explicitly import a historical interleaved hbar=2 probe."""

        from .conventions import beta_xpxp_hbar2_to_qqpp

        return cls(
            tuple(targets),
            tuple(float(value) for value in beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2)),
        )

    @property
    def wires(self) -> tuple[Wire, ...]:
        return tuple(self.targets)


@dataclass(frozen=True, eq=False)
class HomodyneDensity:
    target: Wire
    points: np.ndarray
    angle: float = 0.0

    def __post_init__(self) -> None:
        if self.target.kind is not WireKind.MODE:
            raise ValueError("HomodyneDensity target must be a mode.")
        points = _readonly_array(self.points, dtype=float)
        if points.ndim != 1 or points.size < 2 or not np.all(np.isfinite(points)):
            raise ValueError("homodyne points must contain at least two finite values.")
        if np.any(np.diff(points) <= 0.0):
            raise ValueError("homodyne points must be strictly increasing.")
        if not np.isfinite(self.angle):
            raise ValueError("homodyne angle must be finite.")
        object.__setattr__(self, "points", points)

    @property
    def wires(self) -> tuple[Wire, ...]:
        return (self.target,)


@dataclass(frozen=True)
class ModularHomodyne:
    target: Wire
    period: float
    angle: float = 0.0
    harmonic_cutoff: int = 64
    grid_points: int = 1024

    def __post_init__(self) -> None:
        if self.target.kind is not WireKind.MODE:
            raise ValueError("ModularHomodyne target must be a mode.")
        if not np.isfinite(self.period) or self.period <= 0.0:
            raise ValueError("modular period must be positive and finite.")
        if not np.isfinite(self.angle):
            raise ValueError("modular homodyne angle must be finite.")
        if int(self.harmonic_cutoff) != self.harmonic_cutoff or int(self.harmonic_cutoff) < 0:
            raise ValueError("harmonic_cutoff must be a nonnegative integer.")
        if int(self.grid_points) != self.grid_points or int(self.grid_points) <= 0:
            raise ValueError("grid_points must be a positive integer.")
        if int(self.grid_points) < 2 * int(self.harmonic_cutoff) + 1:
            raise ValueError("grid_points must be at least 2*harmonic_cutoff+1.")

    @property
    def wires(self) -> tuple[Wire, ...]:
        return (self.target,)


RequestType: TypeAlias = QubitProbabilities | Characteristic | HomodyneDensity | ModularHomodyne


@dataclass(frozen=True)
class HybridProgram:
    circuit: HybridCircuit
    requests: tuple[RequestType, ...] = ()

    def __post_init__(self) -> None:
        requests = tuple(self.requests)
        declared = {wire.label: wire for wire in self.circuit.wires}
        for request in requests:
            for wire in request.wires:
                if declared.get(wire.label) != wire:
                    raise ValueError(f"request references undeclared or mistyped wire {wire.label!r}.")
        object.__setattr__(self, "requests", requests)
