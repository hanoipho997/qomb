from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import GKPTHETA_CONVENTION, STANDARD_OPTICS_CONVENTION, mode, qubit
from qomb.hybrid.adapters.cvdv import CvdvDensePlan, estimate_dense_state_bytes
from qomb.hybrid.conventions import (
    LEGACY_XPXP_HBAR2_CONVENTION,
    beta_xpxp_hbar2_to_qqpp,
    xpxp_hbar2_to_qqpp,
)
from qomb.hybrid.operations import z_quadrature_coupling


def test_canonical_contract_and_explicit_legacy_adapter_scaling() -> None:
    assert STANDARD_OPTICS_CONVENTION == GKPTHETA_CONVENTION
    assert np.isclose(
        LEGACY_XPXP_HBAR2_CONVENTION.coordinate_scale_to(GKPTHETA_CONVENTION),
        1.0 / math.sqrt(2.0),
    )
    assert np.isclose(
        LEGACY_XPXP_HBAR2_CONVENTION.generator_coefficient_scale_to(GKPTHETA_CONVENTION),
        math.sqrt(2.0),
    )
    np.testing.assert_allclose(
        xpxp_hbar2_to_qqpp(np.array([2.0, 4.0, 6.0, 8.0])),
        np.array([math.sqrt(2.0), 3.0 * math.sqrt(2.0), 2.0 * math.sqrt(2.0), 4.0 * math.sqrt(2.0)]),
    )
    np.testing.assert_allclose(
        beta_xpxp_hbar2_to_qqpp(np.array([2.0, 4.0, 6.0, 8.0])),
        np.array([2.0 * math.sqrt(2.0), 6.0 * math.sqrt(2.0), 4.0 * math.sqrt(2.0), 8.0 * math.sqrt(2.0)]),
    )


def test_z_q_and_p_coupling_branch_displacements() -> None:
    q = qubit("q")
    m = mode("m")
    q_coupling = z_quadrature_coupling(q, m, quadrature="q", coefficient=0.25)
    p_coupling = z_quadrature_coupling(q, m, quadrature="p", coefficient=0.25)
    assert np.allclose(q_coupling.plus.displacement, [0.0, 0.25])
    assert np.allclose(q_coupling.minus.displacement, [0.0, -0.25])
    assert np.allclose(p_coupling.plus.displacement, [-0.25, 0.0])
    assert np.allclose(p_coupling.minus.displacement, [0.25, 0.0])


def test_cvdv_memory_preflight_exposes_many_mode_boundary() -> None:
    gib = 1 << 30
    assert estimate_dense_state_bytes((1, 10, 10, 10)) == 32 * gib
    plan = CvdvDensePlan((1, 10, 10, 10), memory_budget_bytes=64 * gib, workspace_factor=2.5)
    assert not plan.fits
    with pytest.raises(MemoryError, match="exceeds memory budget"):
        plan.require_fits()
