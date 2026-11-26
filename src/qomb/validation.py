"""Small validation helpers for GKPTheta simulator development."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .state import GKPThetaState


@dataclass(frozen=True)
class BackendComparison:
    """Difference between a native/direct computation and a theta backend."""

    direct: complex
    theta: complex
    abs_error: float
    rel_error: float

    @property
    def passed(self) -> bool:
        return bool(self.abs_error < 1e-8 or self.rel_error < 1e-8)


def _comparison(direct: complex, theta: complex) -> BackendComparison:
    direct = complex(direct)
    theta = complex(theta)
    abs_error = float(abs(theta - direct))
    denom = max(1.0, float(abs(direct)))
    return BackendComparison(direct=direct, theta=theta, abs_error=abs_error, rel_error=abs_error / denom)


def compare_norm_backends(state: GKPThetaState) -> BackendComparison:
    """Compare direct doubled enumeration and theta contraction for the norm."""

    return _comparison(state.log_norm(backend="direct"), state.log_norm(backend="theta"))


def compare_characteristic_backends(state: GKPThetaState, beta_qqpp: Sequence[float]) -> BackendComparison:
    """Compare direct doubled and theta characteristic paths at canonical qqpp beta."""

    return _comparison(
        state.characteristic(beta_qqpp, backend="direct"),
        state.characteristic(beta_qqpp, backend="theta"),
    )


def assert_density_normalized(axis: Sequence[float], density: Sequence[float], *, atol: float = 5e-3) -> float:
    """Return the trapezoid area and raise if it is not close to one."""

    axis_arr = np.asarray(axis, dtype=float)
    dens_arr = np.asarray(density, dtype=float)
    trap = getattr(np, "trapezoid", None) or np.trapz
    area = float(trap(dens_arr, axis_arr))
    if not np.isfinite(area) or abs(area - 1.0) > float(atol):
        raise AssertionError(f"density area {area:.6g} not within {atol} of one")
    return area
