"""Optional HybridLane adapter boundary.

HybridLane is intentionally not a core dependency.  The real tape lowering is
left as the first adapter work package; this module supplies dependency and
fail-closed behavior without importing PennyLane during normal GKPTheta use.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from ..ir import HybridProgram


def hybridlane_available() -> bool:
    return importlib.util.find_spec("hybridlane") is not None


def from_hybridlane_tape(tape: Any) -> HybridProgram:
    if not hybridlane_available():
        raise ModuleNotFoundError(
            "HybridLane is optional and is not installed; install it in a dedicated adapter environment."
        )
    raise NotImplementedError(
        "HybridLane tape lowering is scaffolded but not implemented; preserve unknown gates as OpaqueOperation."
    )
