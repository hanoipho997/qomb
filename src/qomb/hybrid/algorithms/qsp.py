r"""Abelian hybrid QSP over the phase-space ISA.

Alternating qubit rotations and quadrature-``Z`` couplings::

    U = R(phi_d) prod_{k=d}^{1} [ S R(phi_{k-1}) ]
      = R(phi_d) S R(phi_{d-1}) S ... S R(phi_0)

with ``d`` signal applications and ``d+1`` rotations.  ``R(phi_0)`` is applied
first.

Declared convention (adopted, locked by tests -- not extracted from a source)
-----------------------------------------------------------------------------
* **Rotation:** ``R(phi) = exp(-i (phi/2) X)``, i.e.
  :func:`~qomb.hybrid.operations.qubit_rotation` at ``phi=0`` (rotation
  about the ``X`` axis).  ``phi`` is a **Bloch angle**, so the exponent carries
  a **half-angle**: ``R(pi) = -iX``, not ``X``.
* **Signal:** ``S = exp(i t q-hat Z)``, i.e.
  :func:`~qomb.hybrid.operations.z_quadrature_coupling` with
  ``quadrature='q'`` and ``coefficient=t``.  There is **no half-angle** here.

That asymmetry -- half-angle on the rotation, none on the signal -- is a real
convention choice and is locked by
``tests/hybrid/test_qsp.py::test_declared_convention_rotation_has_a_half_angle_and_the_signal_does_not``.

Why "Abelian"
-------------
Every signal is the *same* operator ``exp(i t q-hat Z)`` on one mode, and they
all commute.  Conditioned on the qubit's ``Z`` value the signal displaces ``p``
by ``+/-t``, so a sign path ``(z_1..z_d)`` displaces by ``t sum_k z_k``.  In
coherent-label terms that is ``alpha = i t sum_k z_k / sqrt(2)``.

Because purely imaginary labels are collinear, ``Im(a b^*) = 0`` and
``D(i t/sqrt(2))^n = D(i t n/sqrt(2))`` **exactly**, with no composition phase.
And ``D(i t n/sqrt(2)) = exp(i t n q-hat)``.  Hence the sequence expands as

``U = sum_n M_n (q) exp(i n t q-hat)``

with ``M_n`` a ``2x2`` matrix, and postselecting the qubit on ``<v|`` leaves the
oscillator in

``sum_n c_n exp(i n t q-hat) |psi>``,  ``c_n = <v| M_n |0>``,

i.e. the Laurent polynomial ``f(z) = sum_n c_n z^n`` evaluated at
``z = exp(i t q-hat)``.  This is the block-encoded function.

Two structural facts follow, and both are asserted rather than assumed:

* **Degree.** ``n`` ranges over ``{-d, ..., d}``.
* **Parity.** ``sum_k z_k = d (mod 2)``, so ``M_n = 0`` unless ``n = d (mod 2)``.
  This is QSP's parity constraint, and here it is automatic.

On vacuum or coherent input the conditional state is again a coherent
superposition (of ``p``-displaced vacua), so
:mod:`qomb.hybrid.referees.cat_wigner` is an exact independent oracle.  It
is **not** valid for squeezed input.

Component count
---------------
There are ``d+1`` distinct values of ``sum_k z_k``, so after exact coalescing
the conditional state has at most ``d+1`` components -- **linear in depth**, not
``2^d``.  Coalescing needs *exact* descriptor equality, so the ideal count is
reached when ``2t`` is exactly representable in binary; otherwise floating-point
drift splits some classes.  See ``test_component_count_is_linear_in_depth``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.theta_reference import ThetaReferenceBackend
from ..ir import (
    HybridCircuit,
    HybridProgram,
    Operation,
    QubitUnitary,
    SourceRef,
    Wire,
    WireKind,
)
from ..measurements import MeasurementBranch, pauli_basis_ket, postselect_qubits
from ..operations import qubit_rotation, z_quadrature_coupling
from ..referees import cat_wigner as ref
from ..states.sparse_theta import SparseThetaKet

QSP_SOURCE = SourceRef(
    name="abelian-hybrid-qsp",
    detail="R(phi_d) S R(phi_{d-1}) ... S R(phi_0), S = exp(i t q Z)",
)


def rotation_matrix(phi: float) -> np.ndarray:
    """Return ``R(phi) = exp(-i (phi/2) X)`` -- the declared Bloch half-angle."""

    half = 0.5 * float(phi)
    cos = math.cos(half)
    sin = math.sin(half)
    return np.array([[cos, -1.0j * sin], [-1.0j * sin, cos]], dtype=complex)


@dataclass(frozen=True)
class AbelianQSP:
    """A QSP phase schedule and its signal strength."""

    phases: tuple[float, ...]
    signal_coefficient: float

    def __post_init__(self) -> None:
        phases = tuple(float(value) for value in self.phases)
        if not phases:
            raise ValueError("a QSP schedule needs at least one phase (degree zero).")
        if not all(math.isfinite(value) for value in phases):
            raise ValueError("QSP phases must be finite.")
        coefficient = float(self.signal_coefficient)
        if not math.isfinite(coefficient):
            raise ValueError("the QSP signal coefficient must be finite.")
        object.__setattr__(self, "phases", phases)
        object.__setattr__(self, "signal_coefficient", coefficient)

    @property
    def degree(self) -> int:
        """Number of signal applications: ``len(phases) - 1``."""

        return len(self.phases) - 1

    @property
    def signal_alpha(self) -> complex:
        """Coherent label of one signal branch: ``i t/sqrt(2)``.

        ``exp(i t q Z)`` displaces ``p`` by ``+/-t``, which is
        ``D(+/- i t/sqrt(2))``.
        """

        return 1.0j * self.signal_coefficient / math.sqrt(2.0)

    def signal_matrix(self, theta: float) -> np.ndarray:
        """Return ``exp(i theta Z) = diag(e^{i theta}, e^{-i theta})``."""

        return np.diag([np.exp(1.0j * theta), np.exp(-1.0j * theta)])

    def matrix_laurent(self) -> dict[int, np.ndarray]:
        r"""Return ``{n: M_n}`` with ``U = sum_n M_n (q) z^n``, ``z = exp(i t q)``.

        Computed by Laurent polynomial multiplication in ``O(d^2)`` matrices
        rather than by enumerating the ``2^d`` sign paths.  ``S = diag(z, 1/z)``
        shifts row 0 up by one degree and row 1 down by one.
        """

        poly: dict[int, np.ndarray] = {0: rotation_matrix(self.phases[0])}
        for phase in self.phases[1:]:
            shifted: dict[int, np.ndarray] = {}
            for degree, matrix in poly.items():
                up = np.zeros((2, 2), dtype=complex)
                up[0, :] = matrix[0, :]
                down = np.zeros((2, 2), dtype=complex)
                down[1, :] = matrix[1, :]
                shifted[degree + 1] = shifted.get(degree + 1, 0) + up
                shifted[degree - 1] = shifted.get(degree - 1, 0) + down
            rotation = rotation_matrix(phase)
            poly = {degree: rotation @ matrix for degree, matrix in shifted.items()}
        return poly

    def qubit_unitary_at(self, theta: float) -> np.ndarray:
        """Return the ``2x2`` QSP unitary at signal angle ``theta = t q``."""

        total = np.zeros((2, 2), dtype=complex)
        for degree, matrix in self.matrix_laurent().items():
            total = total + matrix * np.exp(1.0j * degree * float(theta))
        return total

    def laurent_coefficients(self, outcome_ket: Sequence[complex] | None = None) -> dict[int, complex]:
        """Return ``{n: c_n}`` with ``c_n = <v| M_n |0>``.

        ``outcome_ket=None`` means ``<0|``, i.e. postselecting ``Z=+1``.
        """

        ket = (
            np.array([1.0, 0.0], dtype=complex)
            if outcome_ket is None
            else np.asarray(outcome_ket, dtype=complex)
        )
        if ket.shape != (2,):
            raise ValueError(f"the outcome ket must have shape (2,), got {ket.shape}.")
        out: dict[int, complex] = {}
        for degree, matrix in self.matrix_laurent().items():
            value = complex(np.conjugate(ket) @ matrix @ np.array([1.0, 0.0]))
            if value != 0.0:
                out[degree] = value
        return out

    def analytic_output(
        self,
        outcome_ket: Sequence[complex] | None = None,
        alpha_in: complex = 0.0,
    ) -> ref.CoherentSuperposition:
        """Return the **subnormalized** conditional state on coherent input.

        ``sum_n c_n exp(i n t q) |alpha_in>`` with
        ``exp(i n t q) = D(i n t/sqrt(2))`` and
        ``D(a)|alpha_in> = exp(i Im(a alpha_in^*)) |alpha_in + a>``.

        Exact for vacuum and coherent input; **not** valid for squeezed input.
        """

        centre = complex(alpha_in)
        alphas: list[complex] = []
        coefficients: list[complex] = []
        for degree, coefficient in self.laurent_coefficients(outcome_ket).items():
            label = 1.0j * degree * self.signal_coefficient / math.sqrt(2.0)
            phase = np.exp(1.0j * np.imag(label * np.conjugate(centre)))
            alphas.append(centre + label)
            coefficients.append(coefficient * phase)
        if not alphas:  # pragma: no cover - a zero polynomial has no state
            raise ValueError("the QSP outcome has identically zero amplitude.")
        return ref.CoherentSuperposition(tuple(alphas), tuple(coefficients))

    def analytic_success_probability(
        self,
        outcome_ket: Sequence[complex] | None = None,
        alpha_in: complex = 0.0,
    ) -> float:
        """Return ``|| f(exp(i t q)) |psi> ||^2`` for coherent input."""

        return float(self.analytic_output(outcome_ket, alpha_in).norm_squared())


def build_qsp_operations(
    spec: AbelianQSP,
    ancilla: Wire,
    oscillator: Wire,
    *,
    source: SourceRef | None = None,
) -> tuple[Operation, ...]:
    """Return ``[R(phi_0), S, R(phi_1), S, ..., S, R(phi_d)]`` in circuit order."""

    if ancilla.kind is not WireKind.QUBIT:
        raise ValueError("the QSP ancilla must be a qubit.")
    if oscillator.kind is not WireKind.MODE:
        raise ValueError("the QSP oscillator target must be a mode.")
    reference = source or QSP_SOURCE

    operations: list[Operation] = [
        qubit_rotation(ancilla, spec.phases[0], 0.0, source=reference)
    ]
    for phase in spec.phases[1:]:
        operations.append(
            z_quadrature_coupling(
                ancilla,
                oscillator,
                quadrature="q",
                coefficient=spec.signal_coefficient,
                source=reference,
            )
        )
        operations.append(qubit_rotation(ancilla, phase, 0.0, source=reference))
    return tuple(operations)


def build_qsp_circuit(
    spec: AbelianQSP,
    ancilla: Wire,
    oscillator: Wire,
) -> HybridCircuit:
    return HybridCircuit(
        wires=(ancilla, oscillator),
        operations=build_qsp_operations(spec, ancilla, oscillator),
        name="abelian-hybrid-qsp",
        metadata=(
            ("degree", spec.degree),
            ("signal_coefficient", spec.signal_coefficient),
        ),
    )


@dataclass(frozen=True)
class QSPResult:
    """The postselected outcome of one QSP sequence."""

    spec: AbelianQSP
    pre_measurement_state: SparseThetaKet
    branch: MeasurementBranch
    success_probability: float
    accepted_state: SparseThetaKet
    basis: str
    outcome: int
    destructive: bool
    coalesced: bool
    peak_total_components: int
    final_total_components: int

    def diagnostics(self) -> dict[str, Any]:
        return {
            "degree": self.spec.degree,
            "signal_coefficient": self.spec.signal_coefficient,
            "basis": self.basis,
            "outcome": self.outcome,
            "success_probability": self.success_probability,
            "coherent_components": int(self.branch.diagnostics["coherent_components"]),
            "cross_terms_preserved": bool(self.branch.diagnostics["cross_terms_preserved"]),
            "coalesced": self.coalesced,
            "peak_total_components": self.peak_total_components,
            "final_total_components": self.final_total_components,
            "laurent_support": sorted(self.spec.laurent_coefficients(
                pauli_basis_ket((self.basis,), (self.outcome,))
            )),
        }


def run_qsp(
    spec: AbelianQSP,
    ancilla: Wire,
    oscillator: Wire,
    *,
    basis: str = "Z",
    outcome: int = +1,
    initial: SparseThetaKet | None = None,
    destructive: bool = True,
    coalesce: bool = True,
    backend: ThetaReferenceBackend | None = None,
) -> QSPResult:
    """Execute the QSP sequence and postselect the ancilla.

    ``initial=None`` starts from vacuum.  The default ``Z=+1`` postselection
    corresponds to the ``<0|`` block of the QSP unitary.

    ``coalesce=True`` (the default) drives the sequence **layer by layer**,
    summing exactly-identical Gaussian endpoints after every rotation.  This is
    an **algebraic identity, not an approximation** -- no tolerance is applied
    and no observable moves (locked by a test) -- but it is what makes QSP
    practical at depth.

    Coalescing only at the end is not enough: the *intermediate* state still
    reaches ``2^d`` components, which blows the default
    :class:`~qomb.hybrid.states.SparseThetaLimits` around ``d=10`` and makes
    the branch probability, which is ``O(components^2)``, cost ``4^d``
    contractions.  After ``k`` layers there are only ``k+1`` distinct values of
    ``sum_j z_j``, so coalescing per layer holds the state at ``O(d)``
    throughout and the whole pipeline stays polynomial in ``d``.

    ``coalesce=False`` builds the whole circuit and executes it once, leaving
    every sign path separate.  The numbers agree; it is only slower, and it hits
    the resource limits first.
    """

    engine = backend or ThetaReferenceBackend()
    operations = build_qsp_operations(spec, ancilla, oscillator)
    wires = (ancilla, oscillator)

    def total_components(state: SparseThetaKet) -> int:
        return sum(len(s.components) for s in state.branches.values())

    if not coalesce:
        program = HybridProgram(
            circuit=HybridCircuit(wires=wires, operations=operations)
        )
        result = (
            engine.execute(program)
            if initial is None
            else engine.execute_from_state(program, initial)
        )
        pre_measurement = result.final_state
        assert isinstance(pre_measurement, SparseThetaKet)
        peak = total_components(pre_measurement)
    else:
        pre_measurement = initial
        peak = 0 if initial is None else total_components(initial)
        for operation in operations:
            program = HybridProgram(
                circuit=HybridCircuit(wires=wires, operations=(operation,))
            )
            result = (
                engine.execute(program)
                if pre_measurement is None
                else engine.execute_from_state(program, pre_measurement)
            )
            pre_measurement = result.final_state
            assert isinstance(pre_measurement, SparseThetaKet)
            peak = max(peak, total_components(pre_measurement))
            if isinstance(operation, QubitUnitary):
                # Exact, in place: coalesce_exact_gaussian_components mutates and
                # returns self.  This state was just built by the backend, so
                # there is no caller-owned object to protect.
                pre_measurement.coalesce_exact_gaussian_components()

    final_components = total_components(pre_measurement)

    branch = postselect_qubits(
        pre_measurement,
        (ancilla,),
        bases=(basis,),
        outcomes=(outcome,),
        destructive=destructive,
    )
    return QSPResult(
        spec=spec,
        pre_measurement_state=pre_measurement,
        branch=branch,
        success_probability=float(branch.probability),
        accepted_state=branch.normalized_state(),
        basis=str(basis).upper(),
        outcome=int(outcome),
        destructive=destructive,
        coalesced=bool(coalesce),
        peak_total_components=int(peak),
        final_total_components=int(final_components),
    )


def outcome_ket(basis: str = "Z", outcome: int = +1) -> np.ndarray:
    """Return the postselection ket matching :func:`run_qsp`'s arguments."""

    return pauli_basis_ket((basis,), (outcome,))
