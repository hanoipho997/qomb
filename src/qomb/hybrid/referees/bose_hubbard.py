"""Independent fixed-particle-sector Bose-Hubbard referee.

Referee only.  This module is a small dense NumPy propagator used to check
Bosonic Qiskit's Bose-Hubbard tutorial.  It is **not** a GKPTheta capability:
the theta backend has no certified non-Gaussian Kerr/SNAP path, so nothing here
implies GKPTheta can execute this model.

Like ``cat_wigner``, this module deliberately has **no relative imports** so the
external referee script can load it by file path from inside an isolated
environment that has no GKPTheta install.

Model
-----
``H = -J sum_<i,j> (a_i^dag a_j + h.c.) + (U/2) sum_i n_i (n_i - 1) - mu sum_i n_i``

on an open chain.  ``H`` conserves total boson number, so a state with ``N``
bosons on ``L`` sites lives in a sector of dimension ``C(N+L-1, L-1)``; the
tutorial's four-site, four-boson case gives 35.

Two independent conventions traps, both verified empirically
------------------------------------------------------------
**1. The beam-splitter argument order is reversed.**  Bosonic Qiskit's
``ops.bs(theta) = expm(theta * get_op("ad0 a1") - h.c.)``, and ``get_op`` builds
``functools.reduce(kron, ordered_mats)``, so symbol index ``0`` is the *most
significant* tensor factor.  But ``cv_bs`` appends with
``qargs=[*qumode_a, *qumode_b]``, and Qiskit's wire order makes ``qumode_a`` the
*least* significant.  The two orderings cancel, so

``cv_bs(theta, qumode_a, qumode_b) = expm(theta a_b^dag a_a - h.c.)``

i.e. the operator symbols are **reversed** relative to the argument order.  For
a real ``theta`` this flips the beam-splitter's sign, and on a mirror-symmetric
initial state such as ``|2,0,0,2>`` the flip is invisible in the occupations.
:meth:`BoseHubbardModel.bosonic_qiskit_beamsplitter` encodes the verified
convention.

**2. The tutorial's real angle is not the hopping evolution.**  Reproducing
``exp(-i dt H_hop)`` with ``H_hop = -J(a^dag b + h.c.)`` needs a *purely
imaginary* angle, which is what the tutorial's prose means by "a beamsplitter
... with parameter ``theta = -i J dt``".  The notebooks instead pass a **real**
angle.

The two differ by a local gauge.  With ``G = prod_j exp(-i (pi/2) j n_j)``,

``G^dag U1_real G = U1_hopping``

bond by bond, because ``G^dag a_j G = a_j e^{i theta_j}`` with
``theta_{j+1} - theta_j = -pi/2``.  ``G`` is diagonal in the Fock basis, so it
commutes with the SNAP term and leaves every occupation invariant -- which is
exactly why the tutorial's occupation plot looks right while the underlying
amplitudes carry different phases.  An open chain has no loop, so this gauge is
obstruction-free.

Both conventions are provided, and :meth:`BoseHubbardModel.gauge_operator` makes
the map explicit rather than implicit.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.linalg


def fixed_number_basis(num_sites: int, num_bosons: int) -> tuple[tuple[int, ...], ...]:
    """Return every occupation tuple with ``sum(n) == num_bosons``.

    The order is lexicographic in the site index and is the canonical basis
    order for every matrix produced by this module.
    """

    sites = int(num_sites)
    bosons = int(num_bosons)
    if sites <= 0:
        raise ValueError("num_sites must be positive.")
    if bosons < 0:
        raise ValueError("num_bosons must be nonnegative.")

    def enumerate_states(remaining_sites: int, remaining: int) -> Iterator[tuple[int, ...]]:
        if remaining_sites == 1:
            yield (remaining,)
            return
        for occupation in range(remaining + 1):
            for rest in enumerate_states(remaining_sites - 1, remaining - occupation):
                yield (occupation,) + rest

    return tuple(enumerate_states(sites, bosons))


def sector_dimension(num_sites: int, num_bosons: int) -> int:
    """Return ``C(N + L - 1, L - 1)``."""

    return math.comb(int(num_bosons) + int(num_sites) - 1, int(num_sites) - 1)


@dataclass(frozen=True)
class BoseHubbardModel:
    """A fixed-particle-number Bose-Hubbard chain."""

    num_sites: int
    num_bosons: int
    hopping: float = 1.0
    interaction: float = 0.1
    chemical_potential: float = 0.0

    def __post_init__(self) -> None:
        if int(self.num_sites) < 2:
            raise ValueError("num_sites must be at least two for a hopping chain.")
        if int(self.num_bosons) < 0:
            raise ValueError("num_bosons must be nonnegative.")
        for name in ("hopping", "interaction", "chemical_potential"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite.")

    @property
    def basis(self) -> tuple[tuple[int, ...], ...]:
        return fixed_number_basis(self.num_sites, self.num_bosons)

    @property
    def dimension(self) -> int:
        return sector_dimension(self.num_sites, self.num_bosons)

    @property
    def bonds(self) -> tuple[tuple[int, int], ...]:
        """Open-chain nearest-neighbour bonds."""

        return tuple((i, i + 1) for i in range(self.num_sites - 1))

    def index_map(self) -> dict[tuple[int, ...], int]:
        return {state: index for index, state in enumerate(self.basis)}

    def hop_matrix(self, i: int, j: int) -> np.ndarray:
        """Return ``a_i^dag a_j`` in the sector basis."""

        basis = self.basis
        index = self.index_map()
        matrix = np.zeros((len(basis), len(basis)), dtype=complex)
        for column, state in enumerate(basis):
            if state[j] == 0:
                continue
            target = list(state)
            target[j] -= 1
            target[i] += 1
            amplitude = math.sqrt(state[j]) * math.sqrt(state[i] + 1)
            matrix[index[tuple(target)], column] += amplitude
        return matrix

    def number_operator(self, site: int) -> np.ndarray:
        return np.diag(np.array([state[site] for state in self.basis], dtype=complex))

    def occupations(self) -> np.ndarray:
        """Return the ``(dimension, num_sites)`` table of basis occupations."""

        return np.array(self.basis, dtype=float)

    def hopping_hamiltonian(self) -> np.ndarray:
        total = np.zeros((self.dimension, self.dimension), dtype=complex)
        for i, j in self.bonds:
            term = self.hop_matrix(i, j)
            total += term + term.conj().T
        return -float(self.hopping) * total

    def interaction_hamiltonian(self) -> np.ndarray:
        diagonal = np.array(
            [sum(n * (n - 1) for n in state) for state in self.basis], dtype=complex
        )
        return np.diag(0.5 * float(self.interaction) * diagonal)

    def chemical_hamiltonian(self) -> np.ndarray:
        diagonal = np.array([sum(state) for state in self.basis], dtype=complex)
        return np.diag(-float(self.chemical_potential) * diagonal)

    def hamiltonian(self) -> np.ndarray:
        return (
            self.hopping_hamiltonian()
            + self.interaction_hamiltonian()
            + self.chemical_hamiltonian()
        )

    def state_index(self, occupation: Sequence[int]) -> int:
        return self.index_map()[tuple(int(n) for n in occupation)]

    def basis_state(self, occupation: Sequence[int]) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=complex)
        vector[self.state_index(occupation)] = 1.0
        return vector

    # ------------------------------------------------------------------
    # Propagation
    # ------------------------------------------------------------------

    def exact_propagator(self, time: float) -> np.ndarray:
        """Return ``exp(-i H t)`` by Hermitian eigendecomposition."""

        values, vectors = np.linalg.eigh(self.hamiltonian())
        phases = np.exp(-1.0j * float(time) * values)
        return (vectors * phases) @ vectors.conj().T

    def beamsplitter(self, i: int, j: int, theta: complex) -> np.ndarray:
        """Return ``expm(theta a_i^dag a_j - h.c.)`` in the sector basis."""

        term = complex(theta) * self.hop_matrix(i, j)
        return scipy.linalg.expm(term - term.conj().T)

    def bosonic_qiskit_beamsplitter(
        self, mode_a: int, mode_b: int, theta: complex
    ) -> np.ndarray:
        """Return Bosonic Qiskit's ``cv_bs(theta, qumode_a, qumode_b)``.

        Verified empirically to be ``expm(theta a_b^dag a_a - h.c.)``: the
        operator symbols in ``get_op("ad0 a1")`` are reversed relative to the
        ``qargs=[*qumode_a, *qumode_b]`` argument order, because ``get_op``
        makes symbol ``0`` the most significant tensor factor while Qiskit makes
        ``qumode_a`` the least significant.  For a real ``theta`` this flips the
        sign, which a mirror-symmetric initial state hides in the occupations.
        """

        return self.beamsplitter(mode_b, mode_a, theta)

    def snap_layer(self, dt: float) -> np.ndarray:
        """Return ``exp(-i dt (U/2) sum_i n_i(n_i-1))``, the tutorial's U2.

        The tutorial applies one SNAP per site per Fock level ``n``, each with
        phase ``-(U/2) dt n(n-1)``; the product is this diagonal layer.
        """

        diagonal = np.array(
            [sum(n * (n - 1) for n in state) for state in self.basis], dtype=float
        )
        return np.diag(np.exp(-1.0j * float(dt) * 0.5 * float(self.interaction) * diagonal))

    def hopping_layer(self, dt: float, *, convention: str) -> np.ndarray:
        """Return the brickwork beam-splitter layer ``U1``.

        ``convention='real_beamsplitter'`` reproduces the angle the notebooks
        actually pass (``theta = +J dt``, real; ``createU2U1`` sets
        ``theta = -J*dt`` and then passes ``-theta``).  ``convention='hopping'``
        uses the purely imaginary angle ``theta = i J dt`` that actually
        generates ``exp(-i dt H_hop)``.  The two are related by
        :meth:`gauge_operator`.

        Both go through :meth:`bosonic_qiskit_beamsplitter`, so the reversed
        argument order is applied consistently.  The imaginary-angle form is
        symmetric under ``a <-> b`` and is therefore insensitive to it; the real
        form is not.
        """

        if convention == "real_beamsplitter":
            theta: complex = float(self.hopping) * float(dt)
        elif convention == "hopping":
            theta = 1.0j * float(self.hopping) * float(dt)
        else:
            raise ValueError(
                "convention must be 'real_beamsplitter' or 'hopping', "
                f"got {convention!r}."
            )
        layer = np.eye(self.dimension, dtype=complex)
        # Brickwork: even bonds first, then odd bonds, matching the tutorial's
        # range(0, L-1, 2) then range(1, L-1, 2).
        for parity in (0, 1):
            for i, j in self.bonds:
                if i % 2 != parity:
                    continue
                layer = self.bosonic_qiskit_beamsplitter(i, j, theta) @ layer
        return layer

    def trotter_step(self, dt: float, *, convention: str = "real_beamsplitter") -> np.ndarray:
        """Return one tutorial time step ``U2 U1``."""

        return self.snap_layer(dt) @ self.hopping_layer(dt, convention=convention)

    def gauge_operator(self) -> np.ndarray:
        """Return the diagonal gauge ``G = prod_j exp(-i (pi/2) j n_j)``.

        ``G^dag U1_real G = U1_hopping`` bond by bond, and ``G`` commutes with
        the diagonal SNAP layer, so ``G^dag U_step_real G = U_step_hopping``.
        Being diagonal in Fock space, ``G`` leaves every occupation invariant --
        the reason the tutorial's occupation plot hides the difference.

        The sign of the exponent is fixed by the *reversed* beam-splitter
        argument order (see :meth:`bosonic_qiskit_beamsplitter`); it is locked
        by a test rather than asserted here.
        """

        phases = np.array(
            [
                np.exp(-1.0j * (math.pi / 2.0) * sum(site * n for site, n in enumerate(state)))
                for state in self.basis
            ],
            dtype=complex,
        )
        return np.diag(phases)


def occupation_expectations(model: BoseHubbardModel, state: np.ndarray) -> np.ndarray:
    """Return ``<n_i>`` for each site."""

    weights = np.abs(np.asarray(state, dtype=complex)) ** 2
    return weights @ model.occupations()


def total_number(model: BoseHubbardModel, state: np.ndarray) -> float:
    return float(np.sum(occupation_expectations(model, state)))


def tutorial_model() -> BoseHubbardModel:
    """Return the pinned four-site, four-boson tutorial model.

    ``tutorials/medium_article/examples.ipynb``: ``Nsites=4``, ``Nbosons=4``,
    ``J=1``, ``U=0.1``, initial state ``|2,0,0,2>``.  ``createU2U1`` applies no
    chemical-potential rotation, so ``mu=0``.
    """

    return BoseHubbardModel(
        num_sites=4, num_bosons=4, hopping=1.0, interaction=0.1, chemical_potential=0.0
    )


TUTORIAL_INITIAL_OCCUPATION = (2, 0, 0, 2)
