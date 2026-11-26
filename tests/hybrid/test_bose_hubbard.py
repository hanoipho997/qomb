"""Independent fixed-particle-sector Bose-Hubbard referee (WP6).

This is a *referee*, not a GKPTheta capability: nothing here implies the theta
backend can execute the Bose-Hubbard model, which would need a certified
non-Gaussian Kerr/SNAP path.

The load-bearing tests are the two convention traps that a Bosonic Qiskit
comparison walks into, both of which an occupation plot is blind to:

* the beam-splitter argument order is reversed relative to the operator symbols;
* the tutorial's real beam-splitter angle is a gauge transform of the hopping
  evolution, not the hopping evolution itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid.referees.bose_hubbard import (
    TUTORIAL_INITIAL_OCCUPATION,
    BoseHubbardModel,
    fixed_number_basis,
    occupation_expectations,
    sector_dimension,
    total_number,
    tutorial_model,
)

FINAL_TIME = 2.6


@pytest.fixture(scope="module")
def model() -> BoseHubbardModel:
    return tutorial_model()


# --------------------------------------------------------------------------
# The fixed-number sector
# --------------------------------------------------------------------------


def test_tutorial_sector_is_thirty_five_dimensional(model):
    """Four bosons on four sites: ``C(4+4-1, 4-1) = C(7,3) = 35``."""

    assert model.dimension == 35
    assert sector_dimension(4, 4) == math.comb(7, 3) == 35
    assert len(model.basis) == 35


@pytest.mark.parametrize(
    "sites,bosons",
    [(2, 0), (2, 1), (2, 3), (3, 2), (4, 4), (5, 1), (5, 3)],
)
def test_basis_is_complete_distinct_and_number_conserving(sites, bosons):
    basis = fixed_number_basis(sites, bosons)
    assert len(basis) == sector_dimension(sites, bosons)
    assert len(set(basis)) == len(basis)
    assert all(len(state) == sites for state in basis)
    assert all(sum(state) == bosons for state in basis)


def test_basis_is_lexicographically_ordered(model):
    assert list(model.basis) == sorted(model.basis)


def test_tutorial_model_matches_the_pinned_notebook_parameters(model):
    assert (model.num_sites, model.num_bosons) == (4, 4)
    assert model.hopping == 1.0
    assert model.interaction == 0.1
    # createU2U1 applies no chemical-potential rotation.
    assert model.chemical_potential == 0.0
    assert TUTORIAL_INITIAL_OCCUPATION == (2, 0, 0, 2)
    assert model.bonds == ((0, 1), (1, 2), (2, 3))


def test_model_rejects_a_degenerate_chain():
    with pytest.raises(ValueError, match="at least two"):
        BoseHubbardModel(num_sites=1, num_bosons=2)
    with pytest.raises(ValueError, match="nonnegative"):
        BoseHubbardModel(num_sites=3, num_bosons=-1)


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------


def test_hamiltonian_is_hermitian(model):
    hamiltonian = model.hamiltonian()
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T, atol=1e-14)


def test_hop_matrix_has_the_bosonic_amplitude(model):
    """``a_0^dag a_3 |2,0,0,2> = sqrt(2) sqrt(3) |3,0,0,1>``."""

    operator = model.hop_matrix(0, 3)
    source = model.basis_state((2, 0, 0, 2))
    image = operator @ source
    expected = math.sqrt(2) * math.sqrt(3)
    assert image[model.state_index((3, 0, 0, 1))] == pytest.approx(expected)
    assert np.count_nonzero(np.abs(image) > 1e-12) == 1


def test_number_operator_matches_the_basis(model):
    for site in range(4):
        diagonal = np.real(np.diag(model.number_operator(site)))
        np.testing.assert_allclose(diagonal, [state[site] for state in model.basis])


def test_interaction_vanishes_in_the_single_particle_sector():
    """``n(n-1) = 0`` for one boson: the historical tutorial's blind spot."""

    single = BoseHubbardModel(num_sites=5, num_bosons=1, hopping=1.0, interaction=0.1)
    np.testing.assert_allclose(single.interaction_hamiltonian(), 0.0, atol=0.0)


def test_interaction_is_nonzero_in_the_tutorial_sector(model):
    """The four-boson sector genuinely exercises the on-site term."""

    assert np.max(np.abs(model.interaction_hamiltonian())) > 0.0
    # |2,0,0,2> has two doubly-occupied sites: (U/2) * (2*1 + 2*1) = 0.2.
    index = model.state_index((2, 0, 0, 2))
    assert model.interaction_hamiltonian()[index, index].real == pytest.approx(0.2)


# --------------------------------------------------------------------------
# Propagation
# --------------------------------------------------------------------------


def test_exact_propagator_is_unitary_and_identity_at_zero(model):
    np.testing.assert_allclose(model.exact_propagator(0.0), np.eye(35), atol=1e-13)
    propagator = model.exact_propagator(1.3)
    np.testing.assert_allclose(
        propagator.conj().T @ propagator, np.eye(35), atol=1e-12
    )


def test_exact_propagation_conserves_energy_and_number(model):
    initial = model.basis_state(TUTORIAL_INITIAL_OCCUPATION)
    hamiltonian = model.hamiltonian()
    energy0 = np.vdot(initial, hamiltonian @ initial)
    for time in (0.5, 1.3, 2.6):
        state = model.exact_propagator(time) @ initial
        assert np.linalg.norm(state) == pytest.approx(1.0, abs=1e-12)
        assert total_number(model, state) == pytest.approx(4.0, abs=1e-12)
        assert np.vdot(state, hamiltonian @ state).real == pytest.approx(
            energy0.real, abs=1e-11
        )


@pytest.mark.parametrize("convention", ["real_beamsplitter", "hopping"])
def test_trotter_step_is_unitary(model, convention):
    step = model.trotter_step(0.2, convention=convention)
    np.testing.assert_allclose(step.conj().T @ step, np.eye(35), atol=1e-13)


def test_trotter_step_rejects_an_unknown_convention(model):
    with pytest.raises(ValueError, match="convention must be"):
        model.trotter_step(0.2, convention="bogus")


def test_trotter_converges_to_the_exact_propagator(model):
    """Halving ``dt`` at fixed ``T`` must reduce the error monotonically."""

    initial = model.basis_state(TUTORIAL_INITIAL_OCCUPATION)
    exact = model.exact_propagator(FINAL_TIME) @ initial

    infidelities = []
    for dt in (0.2, 0.1, 0.05):
        steps = int(round(FINAL_TIME / dt))
        assert abs(steps * dt - FINAL_TIME) < 1e-12, "dt must divide the final time"
        step = model.trotter_step(dt, convention="hopping")
        state = initial.copy()
        for _ in range(steps):
            state = step @ state
        infidelities.append(1.0 - abs(np.vdot(exact, state)) ** 2)

    assert infidelities[0] > infidelities[1] > infidelities[2]
    assert infidelities[-1] < 1e-3
    # Infidelity is quadratic in the state error, so a first-order Trotter step
    # gives a ~dt^2 infidelity.  Ratios must approach 4, not 2.
    for low, high in zip(infidelities, infidelities[1:]):
        assert 3.5 < low / high < 4.5


# --------------------------------------------------------------------------
# Convention trap 1: the beam-splitter argument order is reversed
# --------------------------------------------------------------------------


def test_bosonic_qiskit_beamsplitter_reverses_the_argument_order(model):
    """``cv_bs(theta, a, b) = expm(theta a_b^dag a_a - h.c.)``.

    ``get_op("ad0 a1")`` makes symbol 0 the most significant tensor factor,
    while ``qargs=[*qumode_a, *qumode_b]`` makes ``qumode_a`` the least
    significant.  Verified against the upstream gate matrix at 2.2e-16.
    """

    theta = 0.3
    np.testing.assert_allclose(
        model.bosonic_qiskit_beamsplitter(0, 1, theta),
        model.beamsplitter(1, 0, theta),
        atol=0.0,
    )
    # For a real angle the direction matters: the two orderings differ.
    assert not np.allclose(
        model.beamsplitter(0, 1, theta), model.beamsplitter(1, 0, theta), atol=1e-6
    )


def test_imaginary_angle_beamsplitter_is_direction_symmetric(model):
    """``expm(i c (a^dag b + h.c.))`` is symmetric under ``a <-> b``.

    This is why the reversed argument order only bites the real-angle form.
    """

    theta = 0.3j
    np.testing.assert_allclose(
        model.beamsplitter(0, 1, theta), model.beamsplitter(1, 0, theta), atol=1e-14
    )


# --------------------------------------------------------------------------
# Convention trap 2: the real angle is a gauge transform of the hopping
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dt", [0.2, 0.1, 0.05, 0.37])
def test_gauge_maps_the_real_beamsplitter_layer_onto_the_hopping_layer(model, dt):
    """``G^dag U1_real G = U1_hopping`` with ``G = prod_j exp(-i (pi/2) j n_j)``."""

    gauge = model.gauge_operator()
    real = model.hopping_layer(dt, convention="real_beamsplitter")
    hopping = model.hopping_layer(dt, convention="hopping")
    np.testing.assert_allclose(gauge.conj().T @ real @ gauge, hopping, atol=1e-13)


def test_gauge_commutes_with_the_snap_layer(model):
    """SNAP is diagonal in Fock space, so the gauge passes through it."""

    gauge = model.gauge_operator()
    snap = model.snap_layer(0.2)
    np.testing.assert_allclose(gauge @ snap, snap @ gauge, atol=1e-15)


@pytest.mark.parametrize("dt", [0.2, 0.05])
def test_gauge_maps_the_full_trotter_step(model, dt):
    gauge = model.gauge_operator()
    real = model.trotter_step(dt, convention="real_beamsplitter")
    hopping = model.trotter_step(dt, convention="hopping")
    np.testing.assert_allclose(gauge.conj().T @ real @ gauge, hopping, atol=1e-13)


def test_gauge_is_unitary_and_diagonal(model):
    gauge = model.gauge_operator()
    np.testing.assert_allclose(gauge.conj().T @ gauge, np.eye(35), atol=1e-14)
    np.testing.assert_allclose(gauge, np.diag(np.diag(gauge)), atol=0.0)


def test_the_gauge_is_invisible_in_the_occupations(model):
    """The whole trap: occupations cannot distinguish the two conventions.

    This is why the tutorial's occupation plot looks correct even though the
    amplitudes carry different phases.
    """

    initial = model.basis_state(TUTORIAL_INITIAL_OCCUPATION)
    real_state = initial.copy()
    hopping_state = initial.copy()
    real_step = model.trotter_step(0.2, convention="real_beamsplitter")
    hopping_step = model.trotter_step(0.2, convention="hopping")
    for _ in range(13):
        real_state = real_step @ real_state
        hopping_state = hopping_step @ hopping_state

    np.testing.assert_allclose(
        occupation_expectations(model, real_state),
        occupation_expectations(model, hopping_state),
        atol=1e-12,
    )
    # ... but the states themselves are genuinely different.
    assert not np.allclose(real_state, hopping_state, atol=1e-6)


# --------------------------------------------------------------------------
# Observables
# --------------------------------------------------------------------------


def test_occupations_of_a_basis_state_are_exact(model):
    state = model.basis_state((2, 0, 0, 2))
    np.testing.assert_allclose(occupation_expectations(model, state), [2, 0, 0, 2], atol=0.0)
    assert total_number(model, state) == pytest.approx(4.0)


def test_trotter_dynamics_conserves_total_number(model):
    state = model.basis_state(TUTORIAL_INITIAL_OCCUPATION)
    step = model.trotter_step(0.2)
    for _ in range(13):
        state = step @ state
        assert total_number(model, state) == pytest.approx(4.0, abs=1e-12)


def test_initial_state_is_symmetric_under_reflection(model):
    """``|2,0,0,2>`` is a palindrome.

    This is exactly why the reversed beam-splitter argument order was invisible
    in the occupations and only showed up in the full state.
    """

    assert TUTORIAL_INITIAL_OCCUPATION == TUTORIAL_INITIAL_OCCUPATION[::-1]
    state = model.basis_state(TUTORIAL_INITIAL_OCCUPATION)
    step = model.trotter_step(0.2)
    for _ in range(13):
        state = step @ state
    occupations = occupation_expectations(model, state)
    np.testing.assert_allclose(occupations, occupations[::-1], atol=1e-12)
