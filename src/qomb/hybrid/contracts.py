"""Capability and execution contracts for hybrid backends."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .ir import HybridProgram, Operation, operation_key


class Guarantee(str, Enum):
    EXACT = "exact"
    CERTIFIED_APPROXIMATION = "certified_approximation"
    REDUCED_MODEL = "reduced_model"
    DENSE_FALLBACK = "dense_fallback"
    UNSUPPORTED = "unsupported"


class Availability(str, Enum):
    AVAILABLE = "available"
    MISSING_DEPENDENCY = "missing_dependency"
    NOT_IMPLEMENTED = "not_implemented"
    RESOURCE_LIMIT = "resource_limit"


@dataclass(frozen=True)
class OperationCapability:
    operation: str
    guarantee: Guarantee
    availability: Availability
    reason: str = ""


@dataclass(frozen=True)
class ExecutionPolicy:
    allow_dense_fallback: bool = False
    allow_reduced_model: bool = False
    max_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.max_memory_bytes is not None and self.max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be positive when supplied.")


@dataclass(frozen=True)
class CapabilityEntry:
    index: int
    operation: Operation
    capability: OperationCapability


@dataclass(frozen=True)
class CapabilityReport:
    backend: str
    entries: tuple[CapabilityEntry, ...]
    policy: ExecutionPolicy

    @staticmethod
    def _entry_allowed(entry: CapabilityEntry, policy: ExecutionPolicy) -> bool:
        cap = entry.capability
        if cap.availability is not Availability.AVAILABLE:
            return False
        if cap.guarantee is Guarantee.UNSUPPORTED:
            return False
        if cap.guarantee is Guarantee.DENSE_FALLBACK and not policy.allow_dense_fallback:
            return False
        if cap.guarantee is Guarantee.REDUCED_MODEL and not policy.allow_reduced_model:
            return False
        return True

    @property
    def executable(self) -> bool:
        return all(self._entry_allowed(entry, self.policy) for entry in self.entries)

    @property
    def first_blocker(self) -> CapabilityEntry | None:
        return next(
            (entry for entry in self.entries if not self._entry_allowed(entry, self.policy)),
            None,
        )


@dataclass(frozen=True)
class BackendProfile:
    """Static capability map used by adapters and early backend scaffolds."""

    name: str
    capabilities: tuple[OperationCapability, ...]
    default: OperationCapability = field(
        default_factory=lambda: OperationCapability(
            operation="*",
            guarantee=Guarantee.UNSUPPORTED,
            availability=Availability.NOT_IMPLEMENTED,
            reason="operation has no backend lowering",
        )
    )

    def analyze(
        self,
        program: HybridProgram,
        policy: ExecutionPolicy | None = None,
    ) -> CapabilityReport:
        by_key = {cap.operation: cap for cap in self.capabilities}
        entries = tuple(
            CapabilityEntry(
                index=index,
                operation=op,
                capability=by_key.get(operation_key(op), self.default),
            )
            for index, op in enumerate(program.circuit.operations)
        )
        return CapabilityReport(self.name, entries, policy or ExecutionPolicy())


@dataclass(frozen=True)
class HybridResult:
    backend: str
    values: tuple[Any, ...]
    certificate: Mapping[str, Any]
    cost: Mapping[str, Any]
    final_state: Any = None


class HybridExecutionError(RuntimeError):
    """Base error for fail-closed hybrid execution."""


class UnsupportedProgramError(HybridExecutionError):
    def __init__(self, report: CapabilityReport):
        blocker = report.first_blocker
        detail = "unknown blocker"
        if blocker is not None:
            cap = blocker.capability
            detail = (
                f"operation {blocker.index} ({operation_key(blocker.operation)}): "
                f"{cap.guarantee.value}/{cap.availability.value}; {cap.reason}"
            )
        super().__init__(f"backend {report.backend!r} cannot execute program: {detail}")
        self.report = report


class HybridBackend(Protocol):
    name: str

    def capabilities(
        self,
        program: HybridProgram,
        policy: ExecutionPolicy | None = None,
    ) -> CapabilityReport: ...

    def execute(
        self,
        program: HybridProgram,
        policy: ExecutionPolicy | None = None,
    ) -> HybridResult: ...
