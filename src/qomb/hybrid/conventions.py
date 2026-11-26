"""Explicit convention boundaries for the hybrid IR.

The hybrid public contract is exactly the package contract: ``hbar=1`` and
``qqpp = (q_0, ..., q_{N-1}, p_0, ..., p_{N-1})``.  Raw phase-space arrays do
not encode their own layout, so the IR never accepts an alternative convention
implicitly.  ``xpxp``/``hbar=2`` survives only in the named adapter helpers
below for external backends and archived data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..conventions import (
    HBAR,
    ORDERING,
    qpqp_to_qqpp,
    qqpp_to_qpqp,
    rescale_coordinate,
    rescale_covariance,
    rescale_generator,
)


@dataclass(frozen=True)
class PhaseSpaceConvention:
    """A declared phase-space convention at an adapter boundary.

    The IR itself requires :data:`GKPTHETA_CONVENTION`; instances with
    ``ordering='xpxp'`` exist solely so adapters can state their source or
    destination rather than passing ambiguous arrays onward.
    """

    hbar: float = HBAR
    ordering: str = ORDERING
    fourier_sign: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            raise ValueError("hbar must be positive and finite.")
        if self.ordering not in {"qqpp", "xpxp", "qpqp"}:
            raise ValueError("ordering must be 'qqpp' or an explicit interleaved 'xpxp'/'qpqp'.")
        if self.fourier_sign not in {-1, 1}:
            raise ValueError("fourier_sign must be +1 or -1.")

    @property
    def vacuum_variance(self) -> float:
        """Vacuum variance of either canonical quadrature."""

        return self.hbar / 2.0

    def coordinate_scale_to(self, target: PhaseSpaceConvention) -> float:
        """Return ``r_target / r_self`` for the same physical quadrature."""

        return math.sqrt(target.hbar / self.hbar)

    def displacement_scale_to(self, target: PhaseSpaceConvention) -> float:
        return self.coordinate_scale_to(target)

    def generator_coefficient_scale_to(self, target: PhaseSpaceConvention) -> float:
        """Return the scale preserving the invariant phase ``beta.T @ r``."""

        return 1.0 / self.coordinate_scale_to(target)


GKPTHETA_CONVENTION = PhaseSpaceConvention(hbar=HBAR, ordering=ORDERING, fourier_sign=1)
"""Only convention accepted by public hybrid IR objects."""

STANDARD_OPTICS_CONVENTION = GKPTHETA_CONVENTION
"""Modern standard-optics/public convention; retained as a compatibility name."""

LEGACY_XPXP_HBAR2_CONVENTION = PhaseSpaceConvention(hbar=2.0, ordering="xpxp", fourier_sign=1)
"""Named historical external boundary; never an IR-internal convention."""


def xpxp_hbar2_to_qqpp(values: np.ndarray, *, covariance: bool = False) -> np.ndarray:
    """Import an explicit legacy physical vector or square matrix.

    ``covariance=False`` converts coordinates/displacements.  For a Weyl
    generator use :func:`beta_xpxp_hbar2_to_qqpp` instead because its scale is
    inverse to a coordinate scale.
    """

    converter = rescale_covariance if covariance else rescale_coordinate
    return qpqp_to_qqpp(converter(values, hbar_from=2.0, hbar_to=HBAR))


def qqpp_to_xpxp_hbar2(values: np.ndarray, *, covariance: bool = False) -> np.ndarray:
    """Export canonical physical vector or square matrix to legacy data."""

    converter = rescale_covariance if covariance else rescale_coordinate
    return converter(qqpp_to_qpqp(values), hbar_from=HBAR, hbar_to=2.0)


def beta_xpxp_hbar2_to_qqpp(values: np.ndarray) -> np.ndarray:
    """Import an explicitly labelled legacy Weyl-generator vector."""

    return qpqp_to_qqpp(rescale_generator(values, hbar_from=2.0, hbar_to=HBAR))


def beta_qqpp_to_xpxp_hbar2(values: np.ndarray) -> np.ndarray:
    """Export a canonical Weyl-generator vector to the legacy boundary."""

    return rescale_generator(qqpp_to_qpqp(values), hbar_from=HBAR, hbar_to=2.0)


__all__ = [
    "PhaseSpaceConvention",
    "GKPTHETA_CONVENTION",
    "STANDARD_OPTICS_CONVENTION",
    "LEGACY_XPXP_HBAR2_CONVENTION",
    "xpxp_hbar2_to_qqpp",
    "qqpp_to_xpxp_hbar2",
    "beta_xpxp_hbar2_to_qqpp",
    "beta_qqpp_to_xpxp_hbar2",
]
