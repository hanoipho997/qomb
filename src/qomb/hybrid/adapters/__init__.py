"""Optional frontend and dense-referee adapters."""

from .cvdv import CvdvDensePlan, estimate_dense_state_bytes
from .hybridlane import hybridlane_available

__all__ = ["CvdvDensePlan", "estimate_dense_state_bytes", "hybridlane_available"]
