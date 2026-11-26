"""CUDA-CVDV dense-grid planning boundary.

No ``src`` import is performed here: the upstream package currently exposes a
generic top-level module name and defaults state helpers to CUDA.  A later
adapter should accept an injected engine factory after upstream environment
selection.  Memory preflight is useful and testable now.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def estimate_dense_state_bytes(register_bits: Sequence[int], *, scalar_bytes: int = 16) -> int:
    bits = tuple(int(value) for value in register_bits)
    if not bits or any(value < 0 for value in bits):
        raise ValueError("register_bits must contain nonnegative integers.")
    if scalar_bytes <= 0:
        raise ValueError("scalar_bytes must be positive.")
    return int(scalar_bytes) * (1 << sum(bits))


@dataclass(frozen=True)
class CvdvDensePlan:
    register_bits: tuple[int, ...]
    memory_budget_bytes: int
    workspace_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.memory_budget_bytes <= 0:
            raise ValueError("memory_budget_bytes must be positive.")
        if self.workspace_factor < 1.0:
            raise ValueError("workspace_factor must be at least one.")
        # Trigger bit validation eagerly.
        estimate_dense_state_bytes(self.register_bits)

    @property
    def raw_state_bytes(self) -> int:
        return estimate_dense_state_bytes(self.register_bits)

    @property
    def estimated_total_bytes(self) -> int:
        return int(self.workspace_factor * self.raw_state_bytes)

    @property
    def fits(self) -> bool:
        return self.estimated_total_bytes <= self.memory_budget_bytes

    def require_fits(self) -> None:
        if not self.fits:
            raise MemoryError(
                "CUDA-CVDV dense plan exceeds memory budget: "
                f"estimated={self.estimated_total_bytes}, budget={self.memory_budget_bytes}."
            )
