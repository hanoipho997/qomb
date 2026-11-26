"""Native Figure 27 reproduction gates (WP4).

Numerical gates asserted here, from the execution plan:

* branch probability absolute error ``<= 2e-12``;
* conditional characteristic max absolute error on ``B`` ``<= 2e-10``;
* X/Z nonselective characteristic max absolute difference on ``B`` ``<= 1e-11``;
* Wigner analytic max error ``<= 2e-9``, mass error ``<= 2e-8``,
  imaginary residue ``<= 1e-10``, parity error ``<= 2e-8``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    Guarantee,
    QubitUnitary,
    ZControlledGaussian,
)
from qomb.hybrid.papers.liu2026_fig27 import (
    ADOPTED_ALPHA,
    ANCILLA,
    OSCILLATOR,
    PANELS,
    SECONDARY_ALPHAS,
    Fig27Result,
    analytic_probability,
    build_fig27_circuit,
    characteristic_cutoff_for,
    execute_fig27,
    probe_set,
    run_fig27,
)

PROBABILITY_TOL = 2e-12
CHARACTERISTIC_TOL = 2e-10
NONSELECTIVE_TOL = 1e-11
WIGNER_ANALYTIC_TOL = 2e-9
WIGNER_MASS_TOL = 2e-8
WIGNER_IMAG_TOL = 1e-10
WIGNER_PARITY_TOL = 2e-8


@pytest.fixture(scope="module")
def adopted() -> Fig27Result:
    """The main reproduction at the adopted ``alpha=2``, computed once."""

    return run_fig27(ADOPTED_ALPHA)


# --------------------------------------------------------------------------
# Circuit construction: ISA operations only
# --------------------------------------------------------------------------


def test_circuit_is_built_from_ordinary_isa_operations():
    """No precomputed cat primitive may appear in the circuit."""

    circuit = build_fig27_circuit(ADOPTED_ALPHA)
    assert circuit.wires == (ANCILLA, OSCILLATOR)
    assert len(circuit.operations) == 3
    first, second, third = circuit.operations
    assert isinstance(first, QubitUnitary)
    assert isinstance(second, ZControlledGaussian)
    assert isinstance(third, QubitUnitary)
    # The conditional displacement is the only oscillator operation, and it is
    # a pure translation pair -- not an opaque state-preparation gate.
    np.testing.assert_allclose(second.plus.matrix, np.eye(2), atol=0)
    # ``D(alpha)`` translates by ``sqrt(2) alpha`` in the canonical hbar=1 frame.
    np.testing.assert_allclose(
        second.plus.displacement, [math.sqrt(2.0) * ADOPTED_ALPHA, 0.0], atol=1e-15
    )
    np.testing.assert_allclose(
        second.minus.displacement, [-math.sqrt(2.0) * ADOPTED_ALPHA, 0.0], atol=1e-15
    )


def test_circuit_retains_source_provenance():
    circuit = build_fig27_circuit(ADOPTED_ALPHA)
    for operation in circuit.operations:
        assert operation.source.version == "arXiv:2407.10381v3"
    assert dict(circuit.metadata)["alpha"] == ADOPTED_ALPHA


def test_backend_executes_the_program_and_returns_a_normalized_joint_state():
    state = execute_fig27(ADOPTED_ALPHA)
    assert state.num_qubits == 1
    assert state.num_modes == 1
    assert state.norm() == pytest.approx(1.0, abs=1e-12)
    # H -> CD -> H leaves both computational branches populated.
    assert set(state.branches) == {0, 1}


# --------------------------------------------------------------------------
# The source contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1.2, 1.4, 2.0])
def test_analytic_probability_contract(alpha):
    suppression = math.exp(-2.0 * alpha**2)
    assert analytic_probability(alpha, "X", +1) == pytest.approx(0.5)
    assert analytic_probability(alpha, "X", -1) == pytest.approx(0.5)
    assert analytic_probability(alpha, "Z", +1) == pytest.approx((1 + suppression) / 2)
    assert analytic_probability(alpha, "Z", -1) == pytest.approx((1 - suppression) / 2)


def test_panel_mapping_assigns_odd_parity_to_m_z_minus_one():
    """Locks the caption typo resolution: odd cat is ``M_Z=-1``."""

    mapping = {(basis, outcome): kind for basis, outcome, kind in PANELS}
    assert mapping[("Z", +1)] == "cat_even"
    assert mapping[("Z", -1)] == "cat_odd"
    assert mapping[("X", +1)] == "coherent_plus"
    assert mapping[("X", -1)] == "coherent_minus"


def test_probe_set_is_the_declared_five_by_five_grid():
    probes = probe_set()
    assert probes.shape == (25, 2)
    assert sorted(set(probes[:, 0])) == [-1.0, -0.5, 0.0, 0.5, 1.0]


def test_characteristic_cutoff_grows_with_alpha():
    """The ring sits at ``|beta|=2 sqrt(2)|alpha|`` at hbar=1, so the cutoff must move."""

    root_two = math.sqrt(2.0)
    assert characteristic_cutoff_for(2.0) == pytest.approx(12.0 * root_two)
    assert characteristic_cutoff_for(1.2) == pytest.approx(10.4 * root_two)
    assert characteristic_cutoff_for(0.0) == pytest.approx(8.0 * root_two)


# --------------------------------------------------------------------------
# Numerical gates at the adopted alpha
# --------------------------------------------------------------------------


def test_all_four_panels_are_present_in_display_order(adopted):
    assert [b.kind for b in adopted.branches] == [kind for _, _, kind in PANELS]


def test_branch_probability_gate(adopted):
    assert adopted.max_probability_error < PROBABILITY_TOL
    assert sum(b.probability for b in adopted.branches if b.basis == "X") == pytest.approx(
        1.0, abs=PROBABILITY_TOL
    )
    assert sum(b.probability for b in adopted.branches if b.basis == "Z") == pytest.approx(
        1.0, abs=PROBABILITY_TOL
    )


def test_conditional_characteristic_gate(adopted):
    assert adopted.max_characteristic_error < CHARACTERISTIC_TOL


def test_nonselective_reconstruction_gate(adopted):
    """X- and Z-basis nonselective averages must agree and equal the mixture."""

    assert adopted.nonselective_xz_max_difference < NONSELECTIVE_TOL
    assert adopted.nonselective_analytic_max_error < CHARACTERISTIC_TOL


def test_wigner_gates(adopted):
    assert adopted.max_wigner_error < WIGNER_ANALYTIC_TOL
    assert adopted.max_wigner_mass_error < WIGNER_MASS_TOL
    assert adopted.max_wigner_imaginary_residue < WIGNER_IMAG_TOL
    assert adopted.max_wigner_parity_error < WIGNER_PARITY_TOL


def test_every_wigner_panel_is_a_certified_approximation(adopted):
    for branch in adopted.branches:
        assert branch.wigner is not None
        assert branch.wigner.guarantee is Guarantee.CERTIFIED_APPROXIMATION


def test_cat_panels_have_opposite_parity_at_the_origin(adopted):
    even = adopted.by_kind("cat_even").wigner.parity_at_origin()
    odd = adopted.by_kind("cat_odd").wigner.parity_at_origin()
    assert even == pytest.approx(+1.0, abs=WIGNER_PARITY_TOL)
    assert odd == pytest.approx(-1.0, abs=WIGNER_PARITY_TOL)


def test_coherent_panels_are_displaced_to_opposite_lobes(adopted):
    """``|+alpha>`` peaks at ``q=+sqrt(2)alpha`` and ``|-alpha>`` at ``q=-sqrt(2)alpha``."""

    for kind, sign in (("coherent_plus", +1.0), ("coherent_minus", -1.0)):
        result = adopted.by_kind(kind).wigner
        index = np.unravel_index(np.argmax(result.wigner), result.wigner.shape)
        peak_x = result.x[index[0]]
        peak_p = result.p[index[1]]
        assert peak_x == pytest.approx(
            sign * math.sqrt(2.0) * ADOPTED_ALPHA, abs=result.discretization.grid_spacing
        )
        assert peak_p == pytest.approx(0.0, abs=result.discretization.grid_spacing)


def test_cross_terms_are_retained_in_every_branch(adopted):
    for branch in adopted.branches:
        assert branch.branch.diagnostics["cross_terms_preserved"] is True
    # The X branches only reach probability 1/2 by coherent cancellation of the
    # opposite lobe across four retained components.
    assert adopted.by_kind("coherent_plus").branch.diagnostics["coherent_components"] == 4


def test_telemetry_is_recorded_for_each_isa_layer(adopted):
    operations = [item["operation"] for item in adopted.telemetry]
    assert any("qubit_unitary" in name for name in operations)
    assert any("z_controlled_gaussian" in name for name in operations)


# --------------------------------------------------------------------------
# Not overfitted to one instance
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", SECONDARY_ALPHAS)
def test_contract_holds_at_secondary_alphas(alpha):
    result = run_fig27(alpha, with_wigner=False)
    assert result.max_probability_error < PROBABILITY_TOL
    assert result.max_characteristic_error < CHARACTERISTIC_TOL
    assert result.nonselective_xz_max_difference < NONSELECTIVE_TOL


def test_complex_alpha_is_supported():
    """``alpha`` is a complex label; the contract must not assume it is real."""

    alpha = 1.1 + 0.8j
    result = run_fig27(alpha, with_wigner=False)
    assert result.max_probability_error < PROBABILITY_TOL
    assert result.max_characteristic_error < CHARACTERISTIC_TOL
    assert result.by_kind("cat_even").analytic_probability == pytest.approx(
        (1 + math.exp(-2 * abs(alpha) ** 2)) / 2
    )
