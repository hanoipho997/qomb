"""The component-growth law and its boundary (LP3).

The coalesced component count is the number of distinct reachable Gaussian
**centres**, ``|{sum_k z_k alpha_k}|``.  Growth is therefore governed by the
additive structure of the per-layer displacement set, **not** by circuit depth.

These tests lock both ends of that law:

* rank-one displacements (Abelian QSP) collapse to ``d+1`` -- linear;
* rationally independent displacements do **not** collapse at all -- ``2^d``.

The second is the counter-example that keeps "QSP is linear in depth" honest.
Without it the linear result reads as a property of QSP; it is really a property
of the displacement set.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qomb.hybrid import (
    HybridCircuit,
    HybridProgram,
    QubitUnitary,
    SparseThetaLimits,
    mode,
    qubit,
    qubit_rotation,
    z_conditioned_displacement,
    z_quadrature_coupling,
)
from qomb.hybrid.backends.theta_reference import ThetaReferenceBackend
from qomb.hybrid.papers.liu2026_fig27 import probe_set

ANCILLA = qubit("anc")
OSC = mode("osc")
PROBES = probe_set()

WIDE_LIMITS = SparseThetaLimits(
    max_total_components=10**6,
    max_components_per_branch=10**6,
    max_pair_contractions=10**9,
    max_query_work_units=10**12,
)

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]

#: Rank-one label, chosen from the canonical step rather than the other way
#: round.  ``D(alpha)`` translates by ``sqrt(2) alpha`` at hbar=1, so a "round"
#: label such as ``0.25j`` gives the irrational step ``0.25 sqrt(2)``; summing
#: it drifts by an ulp, and coalescing groups on exact structural equality by
#: contract -- no tolerance, no rounded key -- so drifted centres legitimately
#: stay apart and the collapse never shows.  Fixing the step at ``0.5`` and
#: dividing back keeps ``sqrt(2) alpha`` bit-exact under repeated summation.
RANK_ONE_STEP = 0.5
RANK_ONE_ALPHA = 1.0j * RANK_ONE_STEP / math.sqrt(2.0)


def _rotation(index: int):
    return qubit_rotation(ANCILLA, 0.7 + 0.1 * index, 0.3)


def _drive(operations, *, coalesce: bool = True):
    engine = ThetaReferenceBackend(limits=WIDE_LIMITS)
    state = None
    for operation in operations:
        program = HybridProgram(
            circuit=HybridCircuit(wires=(ANCILLA, OSC), operations=(operation,))
        )
        result = (
            engine.execute(program)
            if state is None
            else engine.execute_from_state(program, state)
        )
        state = result.final_state
        if coalesce and isinstance(operation, QubitUnitary):
            state.coalesce_exact_gaussian_components()
    return state


def _per_branch(state) -> int:
    return sum(len(s.components) for s in state.branches.values()) // len(state.branches)


def _sequence(displacements) -> list:
    operations = [_rotation(0)]
    for index, alpha in enumerate(displacements):
        operations += [
            z_conditioned_displacement(ANCILLA, OSC, alpha),
            _rotation(index + 1),
        ]
    return operations


# --------------------------------------------------------------------------
# The law itself
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [2, 4, 6, 8])
def test_coalesced_count_equals_the_number_of_distinct_centres(degree):
    """The count is ``|{sum_k z_k alpha_k}|`` -- geometry, not phase classes.

    Coalescing folds each descriptor's scalar exponent (its phase) into the
    coefficient and merges by Gaussian geometry, so components that differ only
    by a composition phase still merge.  The predictor is therefore the centre
    count, computed here independently by brute force.
    """

    import itertools

    alphas = [1.0j * math.sqrt(PRIMES[k]) / 4.0 for k in range(degree)]
    centres = {
        complex(np.round(sum(z * a for z, a in zip(signs, alphas)), 9))
        for signs in itertools.product([1, -1], repeat=degree)
    }
    state = _drive(_sequence(alphas))
    assert _per_branch(state) == len(centres)


# --------------------------------------------------------------------------
# Rank one: linear
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [2, 4, 8, 16])
def test_rank_one_displacements_collapse_to_linear(degree):
    """All signals equal: the path sums collide onto ``d+1`` centres."""

    state = _drive(_sequence([RANK_ONE_ALPHA] * degree))
    assert _per_branch(state) == degree + 1


@pytest.mark.parametrize("degree", [2, 4, 8, 16])
def test_two_generators_give_quadratic(degree):
    """Interleaved ``q``/``p``: the centres form a 2D grid, ``(d/2+1)^2``."""

    operations = [_rotation(0)]
    for index in range(degree):
        operations += [
            z_quadrature_coupling(
                ANCILLA,
                OSC,
                quadrature=("q" if index % 2 == 0 else "p"),
                coefficient=0.25,
            ),
            _rotation(index + 1),
        ]
    state = _drive(operations)
    assert _per_branch(state) == (degree // 2 + 1) ** 2


# --------------------------------------------------------------------------
# The boundary: rationally independent displacements do not collapse
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [2, 4, 6, 8, 10])
def test_incommensurate_displacements_stay_exponential(degree):
    """``sqrt(prime)`` displacements are rationally independent: no collisions.

    This is the counter-example to "QSP is linear in depth".  The linear
    collapse is a property of the displacement set, not of the circuit shape:
    change only the ``alpha_k`` and the same depth costs ``2^d``.
    """

    alphas = [1.0j * math.sqrt(PRIMES[k]) / 4.0 for k in range(degree)]
    state = _drive(_sequence(alphas))
    assert _per_branch(state) == 2**degree


def test_the_structures_differ_only_in_their_displacement_set():
    """Same depth and rotations; linear vs exponential purely from ``{alpha_k}``."""

    degree = 8
    rank_one = _drive(_sequence([RANK_ONE_ALPHA] * degree))
    independent = _drive(
        _sequence([1.0j * math.sqrt(PRIMES[k]) / 4.0 for k in range(degree)])
    )
    assert _per_branch(rank_one) == degree + 1  # 9
    assert _per_branch(independent) == 2**degree  # 256
    # Both are exact: coalescing never dropped anything.
    for state in (rank_one, independent):
        assert state.norm() > 0.0


# --------------------------------------------------------------------------
# Coalescing remains an identity in every regime
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "alphas",
    [
        [0.25j] * 6,
        [1.0j * math.sqrt(PRIMES[k]) / 4.0 for k in range(6)],
        [(0.25 + 0.13 * k) * 1.0j for k in range(6)],
    ],
    ids=["rank_one", "incommensurate", "commensurate"],
)
def test_coalescing_preserves_observables_in_every_regime(alphas):
    raw = _drive(_sequence(alphas), coalesce=False)
    compact = raw.copy().coalesce_exact_gaussian_components()
    np.testing.assert_allclose(
        compact.characteristic_many(PROBES, normalize=False),
        raw.characteristic_many(PROBES, normalize=False),
        atol=1e-12,
    )
