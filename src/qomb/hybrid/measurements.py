"""Exact terminal qubit projection and postselection for sparse theta kets.

The joint ket is ``|Psi> = sum_b |b> tensor |psi_b>`` with ``|psi_b>`` a
coherent theta superposition.  Projecting a subset of qubits onto ``|v>``
gives

``(<v| tensor I) |Psi> = sum_rest |rest> tensor sum_local conj(v[local]) |psi_(local,rest)>``

so each surviving branch is a **coherent** sum of the measured branches'
oscillator states.  Dropping those cross terms would silently turn a projective
measurement into an incoherent mixture, so the reduction below always sums
amplitudes rather than probabilities.

Two surfaces are exposed, and the distinction is deliberate:

* :func:`projective_measurement` enumerates outcomes and therefore accepts only
  a *complete* orthonormal basis (Pauli-basis strings, or a validated square
  basis matrix).  Its branch probabilities sum to one.
* :func:`postselect_qubits` applies a single projector, which may be an
  arbitrary normalized ket.  One ket is not an outcome-complete measurement, so
  it is never accepted by the enumerating surface.

Pauli eigenvalues are ``+1``/``-1``.  Computational bit values ``0``/``1`` are
never accepted as outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ir import Wire, WireKind
from .states.sparse_theta import SparseThetaKet, ThetaComponent, ThetaSuperposition

PAULI_BASES = ("X", "Y", "Z")

_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Columns are the +1 and -1 eigenvectors, in the computational basis.
_PAULI_EIGENVECTORS: dict[str, dict[int, np.ndarray]] = {
    "Z": {
        +1: np.array([1.0, 0.0], dtype=complex),
        -1: np.array([0.0, 1.0], dtype=complex),
    },
    "X": {
        +1: np.array([_INV_SQRT2, _INV_SQRT2], dtype=complex),
        -1: np.array([_INV_SQRT2, -_INV_SQRT2], dtype=complex),
    },
    "Y": {
        +1: np.array([_INV_SQRT2, 1.0j * _INV_SQRT2], dtype=complex),
        -1: np.array([_INV_SQRT2, -1.0j * _INV_SQRT2], dtype=complex),
    },
}


def pauli_eigenvector(basis: str, eigenvalue: int) -> np.ndarray:
    """Return the single-qubit eigenvector of ``basis`` with ``eigenvalue``."""

    key = str(basis).upper()
    if key not in _PAULI_EIGENVECTORS:
        raise ValueError(f"basis must be one of {PAULI_BASES}, got {basis!r}.")
    if eigenvalue not in (+1, -1):
        raise ValueError(
            f"Pauli eigenvalue must be +1 or -1, got {eigenvalue!r}; "
            "computational bit values 0/1 are not eigenvalues."
        )
    return _PAULI_EIGENVECTORS[key][int(eigenvalue)].copy()


def pauli_basis_ket(bases: Sequence[str], outcomes: Sequence[int]) -> np.ndarray:
    """Return the tensor-product eigenvector for a Pauli string.

    The first entry of ``bases`` is the most significant qubit, matching the
    bitstring convention of :class:`~qomb.hybrid.states.SparseThetaKet`.
    """

    bases = tuple(bases)
    outcomes = tuple(outcomes)
    if len(bases) != len(outcomes):
        raise ValueError("bases and outcomes must have the same length.")
    if not bases:
        raise ValueError("at least one basis is required.")
    ket = np.array([1.0], dtype=complex)
    for basis, outcome in zip(bases, outcomes):
        ket = np.kron(ket, pauli_eigenvector(basis, outcome))
    return ket


def _validated_ket(ket: Sequence[complex], num_targets: int) -> np.ndarray:
    vector = np.asarray(ket, dtype=complex)
    dimension = 1 << int(num_targets)
    if vector.shape != (dimension,):
        raise ValueError(f"projection ket must have shape {(dimension,)}, got {vector.shape}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("projection ket must be finite.")
    norm = float(np.linalg.norm(vector))
    if abs(norm - 1.0) > 1e-10:
        raise ValueError(f"projection ket must be normalized; got norm {norm:.12f}.")
    return vector


def _validated_complete_basis(basis_kets: Any, num_targets: int) -> np.ndarray:
    """Return a validated complete orthonormal basis, rows being kets."""

    matrix = np.asarray(basis_kets, dtype=complex)
    dimension = 1 << int(num_targets)
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            "an outcome-complete measurement needs exactly "
            f"{dimension} kets of dimension {dimension}; got shape {matrix.shape}. "
            "A single arbitrary ket is a postselection request -- use postselect_qubits."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("basis kets must be finite.")
    gram = matrix.conj() @ matrix.T
    orthonormality = float(np.max(np.abs(gram - np.eye(dimension))))
    if orthonormality > 1e-10:
        raise ValueError(f"basis kets are not orthonormal: error={orthonormality:.3e}.")
    resolution = matrix.T @ matrix.conj()
    completeness = float(np.max(np.abs(resolution - np.eye(dimension))))
    if completeness > 1e-10:
        raise ValueError(f"basis projectors do not resolve the identity: error={completeness:.3e}.")
    return matrix


def _validated_targets(state: SparseThetaKet, targets: Sequence[Wire]) -> tuple[Wire, ...]:
    wires = tuple(targets)
    if not wires:
        raise ValueError("at least one target qubit is required.")
    if any(wire.kind is not WireKind.QUBIT for wire in wires):
        raise ValueError("measurement targets must be qubit wires.")
    if len(set(wires)) != len(wires):
        raise ValueError("measurement targets must be distinct.")
    if state.num_qubits == 0:
        raise ValueError("state has no qubits to measure.")
    return wires


@dataclass(frozen=True)
class MeasurementBranch:
    """One projected branch of a terminal qubit measurement."""

    label: str
    outcome: tuple[int, ...] | None
    basis_index: int
    probability: float
    subnormalized_state: SparseThetaKet | None
    measured_wires: tuple[Wire, ...]
    surviving_qubit_wires: tuple[Wire, ...]
    surviving_mode_wires: tuple[Wire, ...]
    destructive: bool
    diagnostics: Mapping[str, Any]

    @property
    def is_supported(self) -> bool:
        """True when the branch has nonzero probability and a usable state."""

        return self.subnormalized_state is not None

    def normalized_state(self) -> SparseThetaKet:
        """Return the normalized conditional state.

        The PRX conditional Wigner definition is subnormalized, while algorithm
        users almost always want the normalized conditional state, so both are
        exposed and neither is implicit.
        """

        if self.subnormalized_state is None or self.probability <= 0.0:
            raise ZeroDivisionError(
                f"branch {self.label!r} has probability {self.probability:.3e}; "
                "it has no normalized conditional state."
            )
        return _scaled_state(self.subnormalized_state, 1.0 / math.sqrt(self.probability))


def _scaled_state(state: SparseThetaKet, factor: complex) -> SparseThetaKet:
    """Return a copy of ``state`` with every coherent coefficient scaled."""

    scale = complex(factor)
    branches = {
        bitstring: ThetaSuperposition(
            tuple(
                ThetaComponent(scale * component.coefficient, component.state)
                for component in superposition.components
            )
        )
        for bitstring, superposition in state.branches.items()
    }
    return SparseThetaKet(
        state.num_qubits,
        state.modes,
        branches,
        state.limits,
        qubit_wires=state.qubit_wires,
    )


def _remove_positions(bitstring: int, removed: frozenset[int], num_qubits: int) -> int:
    out = 0
    for index in range(num_qubits):
        if index in removed:
            continue
        shift = num_qubits - 1 - index
        out = (out << 1) | ((int(bitstring) >> shift) & 1)
    return out


def _project_onto_ket(
    state: SparseThetaKet,
    targets: tuple[Wire, ...],
    ket: np.ndarray,
    *,
    destructive: bool,
) -> tuple[SparseThetaKet | None, float, dict[str, Any]]:
    """Return ``(subnormalized state, probability, diagnostics)`` for ``<ket|``.

    Every surviving branch keeps the full coherent sum over the measured
    subspace; no cross term between measured basis states is dropped.
    """

    positions = state._positions(targets)
    removed = frozenset(positions)
    num_qubits = state.num_qubits

    # Coherent reduction: rest -> sum_local conj(v[local]) |psi_(local, rest)>.
    reduced: dict[int, list[ThetaComponent]] = {}
    contributing_sources = 0
    for bitstring, superposition in state.branches.items():
        local = SparseThetaKet._local_basis(bitstring, positions, num_qubits)
        amplitude = np.conjugate(ket[local])
        if amplitude == 0.0:
            continue
        contributing_sources += 1
        rest = _remove_positions(bitstring, removed, num_qubits)
        bucket = reduced.setdefault(rest, [])
        bucket.extend(
            ThetaComponent(amplitude * component.coefficient, component.state)
            for component in superposition.components
            if amplitude * component.coefficient != 0.0
        )

    reduced = {rest: components for rest, components in reduced.items() if components}
    if not reduced:
        diagnostics = {
            "contracted_source_branches": int(contributing_sources),
            "surviving_branches": 0,
            "coherent_components": 0,
            "cross_terms_preserved": True,
        }
        return None, 0.0, diagnostics

    reduced_superpositions = {
        rest: ThetaSuperposition(tuple(components)) for rest, components in reduced.items()
    }

    # ||P|Psi>||^2 is basis independent; the |v> factor is normalized, so the
    # destructive and non-destructive forms share this probability.
    probability = float(
        sum(superposition.norm_squared() for superposition in reduced_superpositions.values())
    )

    surviving_qubit_wires = tuple(
        wire for index, wire in enumerate(state.qubit_wires or ()) if index not in removed
    )

    if destructive:
        branches = reduced_superpositions
        out_num_qubits = num_qubits - len(targets)
        out_wires = surviving_qubit_wires
    else:
        branches = {}
        for rest, superposition in reduced_superpositions.items():
            for local, amplitude in enumerate(ket):
                if amplitude == 0.0:
                    continue
                restored = _restore_positions(rest, positions, local, num_qubits)
                branches[restored] = ThetaSuperposition(
                    tuple(
                        ThetaComponent(amplitude * component.coefficient, component.state)
                        for component in superposition.components
                        if amplitude * component.coefficient != 0.0
                    )
                )
        out_num_qubits = num_qubits
        out_wires = state.qubit_wires

    projected = SparseThetaKet(
        out_num_qubits,
        state.modes,
        branches,
        state.limits,
        qubit_wires=out_wires,
    )
    diagnostics = {
        "contracted_source_branches": int(contributing_sources),
        "surviving_branches": int(len(branches)),
        "coherent_components": int(
            sum(len(superposition.components) for superposition in branches.values())
        ),
        "max_components_per_branch": int(
            max((len(s.components) for s in branches.values()), default=0)
        ),
        "cross_terms_preserved": True,
        "subnormalized_norm": float(math.sqrt(max(0.0, probability))),
    }
    return projected, probability, diagnostics


def _restore_positions(
    rest: int,
    positions: Sequence[int],
    local: int,
    num_qubits: int,
) -> int:
    """Interleave a local target value back into a reduced bitstring."""

    removed = sorted(positions)
    target_count = len(tuple(positions))
    out = 0
    rest_index = 0
    rest_width = num_qubits - target_count
    for index in range(num_qubits):
        if index in set(removed):
            local_position = list(positions).index(index)
            bit = (int(local) >> (target_count - 1 - local_position)) & 1
        else:
            bit = (int(rest) >> (rest_width - 1 - rest_index)) & 1
            rest_index += 1
        out = (out << 1) | bit
    return out


def postselect_qubits(
    state: SparseThetaKet,
    targets: Sequence[Wire],
    *,
    bases: Sequence[str] | None = None,
    outcomes: Sequence[int] | None = None,
    ket: Sequence[complex] | None = None,
    destructive: bool = True,
) -> MeasurementBranch:
    """Apply a single projector and return the resulting branch.

    Supply either ``bases``/``outcomes`` for a Pauli projector, or ``ket`` for
    an arbitrary normalized projection vector.  A single ket is *not* an
    outcome-complete measurement, which is why it is only accepted here.
    """

    wires = _validated_targets(state, targets)
    if ket is not None:
        if bases is not None or outcomes is not None:
            raise ValueError("supply either ket or bases/outcomes, not both.")
        vector = _validated_ket(ket, len(wires))
        label = "postselect:<v|"
        outcome_tuple = None
    else:
        if bases is None or outcomes is None:
            raise ValueError("Pauli postselection needs both bases and outcomes.")
        bases_tuple = tuple(str(b).upper() for b in bases)
        outcome_tuple = tuple(int(o) for o in outcomes)
        if len(bases_tuple) != len(wires) or len(outcome_tuple) != len(wires):
            raise ValueError("bases and outcomes must have one entry per target wire.")
        vector = pauli_basis_ket(bases_tuple, outcome_tuple)
        label = _pauli_label(bases_tuple, outcome_tuple)

    projected, probability, diagnostics = _project_onto_ket(
        state, wires, vector, destructive=destructive
    )
    diagnostics = {**diagnostics, "outcome_complete": False, "projector_source": "postselection"}
    return MeasurementBranch(
        label=label,
        outcome=outcome_tuple,
        basis_index=0,
        probability=probability,
        subnormalized_state=projected,
        measured_wires=wires,
        surviving_qubit_wires=tuple(
            wire for wire in (state.qubit_wires or ()) if wire not in set(wires)
        )
        if destructive
        else tuple(state.qubit_wires or ()),
        surviving_mode_wires=tuple(state.modes),
        destructive=destructive,
        diagnostics=diagnostics,
    )


def _pauli_label(bases: Sequence[str], outcomes: Sequence[int]) -> str:
    return ",".join(
        f"{basis}={'+1' if outcome > 0 else '-1'}" for basis, outcome in zip(bases, outcomes)
    )


def projective_measurement(
    state: SparseThetaKet,
    targets: Sequence[Wire],
    *,
    bases: Sequence[str] | None = None,
    basis_kets: Any | None = None,
    outcomes: Sequence[Sequence[int]] | None = None,
    destructive: bool = True,
) -> tuple[MeasurementBranch, ...]:
    """Enumerate the branches of a terminal projective measurement.

    ``bases`` gives one Pauli letter per target wire and enumerates all
    ``2**len(targets)`` eigenvalue strings.  ``basis_kets`` instead takes an
    explicit square basis matrix (rows are kets), validated to be orthonormal
    and to resolve the identity.  Exactly one of the two must be supplied.

    ``outcomes`` optionally restricts which branches of the *complete* basis are
    returned; the completeness validation is unaffected, and the restriction is
    recorded in each branch's diagnostics.
    """

    wires = _validated_targets(state, targets)
    if (bases is None) == (basis_kets is None):
        raise ValueError("supply exactly one of bases or basis_kets.")

    if bases is not None:
        bases_tuple = tuple(str(b).upper() for b in bases)
        if len(bases_tuple) != len(wires):
            raise ValueError("bases must have one entry per target wire.")
        for basis in bases_tuple:
            if basis not in _PAULI_EIGENVECTORS:
                raise ValueError(f"basis must be one of {PAULI_BASES}, got {basis!r}.")
        eigenvalue_strings = _enumerate_eigenvalues(len(wires))
        vectors = [pauli_basis_ket(bases_tuple, values) for values in eigenvalue_strings]
        labels = [_pauli_label(bases_tuple, values) for values in eigenvalue_strings]
        projector_source = f"pauli:{''.join(bases_tuple)}"
    else:
        matrix = _validated_complete_basis(basis_kets, len(wires))
        eigenvalue_strings = [None] * matrix.shape[0]
        vectors = [matrix[index] for index in range(matrix.shape[0])]
        labels = [f"basis[{index}]" for index in range(matrix.shape[0])]
        projector_source = "validated_complete_basis"

    selected: set[tuple[int, ...]] | None = None
    if outcomes is not None:
        if bases is None:
            raise ValueError("outcomes may only restrict a Pauli-basis measurement.")
        selected = {tuple(int(value) for value in item) for item in outcomes}
        for item in selected:
            if any(value not in (+1, -1) for value in item):
                raise ValueError(
                    f"outcomes must be Pauli eigenvalues +1/-1, got {item!r}; "
                    "computational bit values 0/1 are not eigenvalues."
                )
            if len(item) != len(wires):
                raise ValueError("each outcome must have one eigenvalue per target wire.")
            if item not in set(eigenvalue_strings):
                raise ValueError(f"outcome {item!r} is not in the enumerated basis.")

    branches: list[MeasurementBranch] = []
    surviving = tuple(wire for wire in (state.qubit_wires or ()) if wire not in set(wires))
    for index, (vector, label, values) in enumerate(zip(vectors, labels, eigenvalue_strings)):
        if selected is not None and values not in selected:
            continue
        projected, probability, diagnostics = _project_onto_ket(
            state, wires, vector, destructive=destructive
        )
        diagnostics = {
            **diagnostics,
            "outcome_complete": selected is None,
            "projector_source": projector_source,
            "basis_size": len(vectors),
        }
        branches.append(
            MeasurementBranch(
                label=label,
                outcome=values,
                basis_index=index,
                probability=probability,
                subnormalized_state=projected,
                measured_wires=wires,
                surviving_qubit_wires=surviving if destructive else tuple(state.qubit_wires or ()),
                surviving_mode_wires=tuple(state.modes),
                destructive=destructive,
                diagnostics=diagnostics,
            )
        )
    return tuple(branches)


def _enumerate_eigenvalues(count: int) -> list[tuple[int, ...]]:
    """Enumerate Pauli eigenvalue strings in bitstring order (``+1`` first)."""

    strings: list[tuple[int, ...]] = []
    for index in range(1 << int(count)):
        values = tuple(
            -1 if (index >> (count - 1 - position)) & 1 else +1 for position in range(count)
        )
        strings.append(values)
    return strings
