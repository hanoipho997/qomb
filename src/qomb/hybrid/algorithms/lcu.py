r"""Generic LCU (linear combination of unitaries) over the phase-space ISA.

For ``A = sum_j c_j U_j`` with ``c_j > 0`` and ``s = sum_j c_j``::

    PREPARE  |0^m>            = (1/sqrt(s)) sum_j sqrt(c_j) |j>
    SELECT   |j> tensor |psi> = |j> tensor U_j |psi>
    UNPREPARE                 = PREPARE^dagger

    (<0^m| tensor I) UNPREPARE SELECT PREPARE (|0^m> tensor |psi>) = A|psi> / s

so postselecting every ancilla on ``|0>`` yields ``A|psi>/s`` with probability
``|| A|psi> ||^2 / s^2``.

This module implements the case ``U_j = D(alpha_j)``, a **linear combination of
displacements**, which stays exactly inside the sparse theta representation.
Everything is built from ordinary ISA constructors; no opaque gate is used.

Lowering SELECT onto product-Z conditioning
-------------------------------------------
The IR conditions Gaussians on a *product* of control-qubit ``Z`` values
(:class:`~qomb.hybrid.ir.ZControlledGaussian`), not on a projector
``|j><j|``.  The bridge is the Walsh-Hadamard expansion: any function on ``m``
bits expands over subset parities,

``alpha_j = sum_{S subset [m]} c_S chi_S(j)``,  ``chi_S(j) = prod_{i in S} (-1)^{j_i}``,

and displacements add, so applying one product-Z-conditioned displacement of
amplitude ``c_S`` per subset ``S`` accumulates exactly ``alpha_j`` on branch
``j``.  Subsets with ``c_S = 0`` are dropped, which makes the common structured
cases cheap automatically: an ``alpha_j`` that is *linear* in the bits of ``j``
(each ancilla carrying its own displacement) leaves only the ``m`` singletons
plus a constant, so SELECT costs ``m+1`` operations rather than ``2^m``.

The composition phase is real and must be corrected
---------------------------------------------------
Displacements compose as ``D(a) D(b) = D(a+b) exp(i Im(a b^*))``, and this
backend implements that phase exactly (verified, not assumed).  Applying the
subset factors in order therefore realises ``exp(i phi_j) D(alpha_j)`` on branch
``j``, not ``D(alpha_j)``.  The builder computes ``phi_j`` in closed form from
the factor order and appends a diagonal ``QubitUnitary`` of ``exp(-i phi_j)``,
making SELECT exact for arbitrary complex ``alpha_j``.

When every ``c_S`` is collinear in the complex plane -- which covers Figure 27,
Bohnmann's Figure 2, and Abelian QSP -- all ``Im(c_S c_T^*)`` vanish, ``phi_j``
is identically zero, and the correction is the identity.  It is emitted only
when it is needed.

Relation to existing work in this repository
--------------------------------------------
* Liu Figure 27 (``papers/liu2026_fig27``) is exactly the ``m=1`` uniform case
  ``A = (D(+alpha) + D(-alpha))/2`` on vacuum.  For ``m=1`` and equal weights the
  PREPARE built here *is* the Hadamard, so this builder reproduces that circuit
  operation-for-operation, not merely numerically.
* Bohnmann Figure 2 (``papers/bohnmann2025``) is the same ``m=1`` structure on a
  squeezed vacuum.
* On **vacuum** input the output ``A|vac>/s = sum_j (c_j/s) |alpha_j>`` is a
  coherent superposition, so ``referees.cat_wigner.CoherentSuperposition`` is an
  exact independent oracle.  On squeezed input it is not -- use
  ``referees.displaced_squeezed`` instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends.theta_reference import ThetaReferenceBackend
from ..ir import (
    AffineGaussian,
    HybridCircuit,
    HybridProgram,
    Operation,
    QubitUnitary,
    SourceRef,
    Wire,
    WireKind,
    ZControlledGaussian,
)
from ..measurements import MeasurementBranch, postselect_qubits
from ..operations import (
    computational_conditional_displacement,
)
from ..operations import (
    displacement as displacement_op,
)
from ..referees import cat_wigner as ref
from ..states.sparse_theta import SparseThetaKet

LCU_SOURCE = SourceRef(
    name="phase-space-lcu",
    detail="PREPARE -> SELECT -> UNPREPARE for A = sum_j c_j D(alpha_j)",
)

#: Below this, a Walsh coefficient counts as exactly absent.
_WALSH_DROP_TOLERANCE = 0.0


@dataclass(frozen=True)
class LCUTerm:
    """One term ``c_j D(alpha_j)`` of ``A``."""

    coefficient: float
    alpha: complex

    def __post_init__(self) -> None:
        coefficient = float(self.coefficient)
        alpha = complex(self.alpha)
        if not math.isfinite(coefficient) or coefficient <= 0.0:
            raise ValueError(
                f"LCU coefficients must be positive and finite, got {self.coefficient!r}. "
                "Fold any sign or phase into alpha, or into the unitary."
            )
        if not np.isfinite(alpha.real) or not np.isfinite(alpha.imag):
            raise ValueError("LCU alpha must be finite.")
        object.__setattr__(self, "coefficient", coefficient)
        object.__setattr__(self, "alpha", alpha)


@dataclass(frozen=True)
class DisplacementLCU:
    """``A = sum_j c_j D(alpha_j)`` and its PREPARE/SELECT data."""

    terms: tuple[LCUTerm, ...]

    def __post_init__(self) -> None:
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("an LCU needs at least one term.")
        object.__setattr__(self, "terms", terms)

    @classmethod
    def from_pairs(cls, pairs: Sequence[tuple[float, complex]]) -> DisplacementLCU:
        return cls(tuple(LCUTerm(coefficient, alpha) for coefficient, alpha in pairs))

    @classmethod
    def uniform(cls, alphas: Sequence[complex]) -> DisplacementLCU:
        return cls(tuple(LCUTerm(1.0, alpha) for alpha in alphas))

    @property
    def num_terms(self) -> int:
        return len(self.terms)

    @property
    def num_ancillas(self) -> int:
        """Ancillas needed to index the terms: ``ceil(log2(L))``, at least one."""

        return max(1, math.ceil(math.log2(self.num_terms)))

    @property
    def padded_size(self) -> int:
        return 1 << self.num_ancillas

    @property
    def normalization(self) -> float:
        """``s = sum_j c_j``."""

        return float(sum(term.coefficient for term in self.terms))

    def padded_coefficients(self) -> np.ndarray:
        """Return ``c_j`` padded with zeros to ``2^m``.

        Padded entries carry weight zero, so PREPARE never populates them and
        they contribute nothing to ``A``.
        """

        out = np.zeros(self.padded_size, dtype=float)
        out[: self.num_terms] = [term.coefficient for term in self.terms]
        return out

    def padded_alphas(self) -> np.ndarray:
        """Return ``alpha_j`` padded with zeros to ``2^m``.

        The padded labels are unobservable (their weight is zero); zero is
        chosen because it keeps the Walsh expansion as sparse as possible.
        """

        out = np.zeros(self.padded_size, dtype=complex)
        out[: self.num_terms] = [term.alpha for term in self.terms]
        return out

    def prepare_amplitudes(self) -> np.ndarray:
        """Return ``sqrt(c_j / s)``, the first column of PREPARE."""

        return np.sqrt(self.padded_coefficients() / self.normalization)

    def prepare_matrix(self) -> np.ndarray:
        """Return a real orthogonal PREPARE with ``PREPARE|0^m> = sum_j sqrt(c_j/s)|j>``.

        Built as a Householder reflection, which is Hermitian and involutory, so
        for the ``m=1`` uniform case it *is* the Hadamard.  Any unitary with the
        right first column would do; this one is deterministic and needs no
        orthogonalization pass.
        """

        target = self.prepare_amplitudes()
        dimension = target.size
        basis = np.zeros(dimension, dtype=float)
        basis[0] = 1.0
        v = basis - target
        norm_squared = float(v @ v)
        if norm_squared <= 1e-30:
            return np.eye(dimension, dtype=complex)
        matrix = np.eye(dimension) - 2.0 * np.outer(v, v) / norm_squared
        return np.asarray(matrix, dtype=complex)

    def walsh_terms(self) -> tuple[tuple[int, complex], ...]:
        """Return the nonzero ``(subset mask, c_S)`` of the Walsh expansion.

        ``c_S = 2^-m sum_j alpha_j chi_S(j)``.  Zero coefficients are dropped, so
        a linear ``alpha_j`` yields only singletons plus a constant.
        """

        alphas = self.padded_alphas()
        m = self.num_ancillas
        out: list[tuple[int, complex]] = []
        for mask in range(1 << m):
            total = 0.0 + 0.0j
            for j in range(1 << m):
                parity = bin(mask & j).count("1") & 1
                total += (-alphas[j]) if parity else alphas[j]
            coefficient = total / (1 << m)
            if abs(coefficient) > _WALSH_DROP_TOLERANCE:
                out.append((mask, complex(coefficient)))
        return tuple(out)

    def composition_phases(self) -> np.ndarray:
        """Return ``exp(i phi_j)``, the phase the ordered factors accumulate.

        ``D(d_K)...D(d_1) = D(sum_k d_k) exp(i sum_k Im(d_k (sum_{l<k} d_l)^*))``.
        """

        factors = self.walsh_terms()
        phases = np.ones(self.padded_size, dtype=complex)
        for j in range(self.padded_size):
            accumulated = 0.0 + 0.0j
            angle = 0.0
            for mask, coefficient in factors:
                parity = bin(mask & j).count("1") & 1
                step = -coefficient if parity else coefficient
                angle += float(np.imag(step * np.conjugate(accumulated)))
                accumulated += step
            phases[j] = np.exp(1.0j * angle)
        return phases

    def needs_phase_correction(self) -> bool:
        return bool(np.max(np.abs(self.composition_phases() - 1.0)) > 1e-14)

    def analytic_operator_output(self, alpha_in: complex = 0.0) -> ref.CoherentSuperposition:
        """Return ``A|alpha_in>/s`` as an exact coherent superposition.

        ``D(alpha_j)|alpha_in> = exp(i Im(alpha_j alpha_in^*)) |alpha_in + alpha_j>``,
        so the LCU output on any coherent input is again a coherent
        superposition.  Vacuum input (the default) is the common case.

        This is the independent oracle for the vacuum-input contract; it is
        **not** valid for squeezed input.
        """

        centre = complex(alpha_in)
        alphas: list[complex] = []
        coefficients: list[complex] = []
        for term in self.terms:
            phase = np.exp(1.0j * np.imag(term.alpha * np.conjugate(centre)))
            alphas.append(centre + term.alpha)
            coefficients.append((term.coefficient / self.normalization) * phase)
        return ref.CoherentSuperposition(tuple(alphas), tuple(coefficients))

    def analytic_success_probability(self, alpha_in: complex = 0.0) -> float:
        """Return ``|| A|psi> ||^2 / s^2`` for coherent input."""

        return float(self.analytic_operator_output(alpha_in).norm_squared())


def build_prepare(
    spec: DisplacementLCU,
    ancillas: Sequence[Wire],
    *,
    source: SourceRef | None = None,
) -> QubitUnitary:
    wires = _validated_ancillas(spec, ancillas)
    return QubitUnitary(
        spec.prepare_matrix(),
        wires,
        source=source or SourceRef("lcu-prepare", detail=LCU_SOURCE.detail),
    )


def build_unprepare(
    spec: DisplacementLCU,
    ancillas: Sequence[Wire],
    *,
    source: SourceRef | None = None,
) -> QubitUnitary:
    wires = _validated_ancillas(spec, ancillas)
    return QubitUnitary(
        spec.prepare_matrix().conj().T,
        wires,
        source=source or SourceRef("lcu-unprepare", detail=LCU_SOURCE.detail),
    )


def build_select(
    spec: DisplacementLCU,
    ancillas: Sequence[Wire],
    oscillator: Wire,
    *,
    source: SourceRef | None = None,
) -> tuple[Operation, ...]:
    """Return the operations realising ``SELECT = sum_j |j><j| tensor D(alpha_j)``.

    One product-Z-conditioned displacement per nonzero Walsh subset, in mask
    order, followed by the diagonal phase correction when it is not the
    identity.
    """

    wires = _validated_ancillas(spec, ancillas)
    if oscillator.kind is not WireKind.MODE:
        raise ValueError("LCU oscillator target must be a mode.")
    reference = source or SourceRef("lcu-select", detail=LCU_SOURCE.detail)

    operations: list[Operation] = []
    for mask, coefficient in spec.walsh_terms():
        if mask == 0:
            # Unconditioned constant displacement.
            operations.append(
                displacement_op(
                    oscillator,
                    math.sqrt(2.0) * coefficient.real,
                    math.sqrt(2.0) * coefficient.imag,
                    source=reference,
                )
            )
            continue
        controls = tuple(wires[i] for i in range(len(wires)) if (mask >> (len(wires) - 1 - i)) & 1)
        # chi_S = +1 branch gets +c_S, chi_S = -1 branch gets -c_S.
        operations.append(
            _product_z_displacement(controls, oscillator, coefficient, reference)
        )

    phases = spec.composition_phases()
    if np.max(np.abs(phases - 1.0)) > 1e-14:
        operations.append(
            QubitUnitary(
                np.diag(np.conjugate(phases)),
                wires,
                source=SourceRef(
                    "lcu-select-phase-correction",
                    detail="cancels the D(a)D(b)=D(a+b)exp(i Im(a b*)) composition phase",
                ),
            )
        )
    return tuple(operations)


def _product_z_displacement(
    controls: tuple[Wire, ...],
    oscillator: Wire,
    coefficient: complex,
    source: SourceRef,
) -> ZControlledGaussian:
    """Return ``exp(chi_S(Z) (c a^dag - c^* a))`` for the control subset ``S``."""

    if len(controls) == 1:
        return computational_conditional_displacement(
            controls[0], oscillator, coefficient, -coefficient, source=source
        )
    plus = AffineGaussian(
        np.eye(2),
        math.sqrt(2.0) * np.array([coefficient.real, coefficient.imag]),
        (oscillator,),
        source=source,
    )
    minus = AffineGaussian(
        np.eye(2),
        -math.sqrt(2.0) * np.array([coefficient.real, coefficient.imag]),
        (oscillator,),
        source=source,
    )
    return ZControlledGaussian(controls, plus, minus, source=source)


def build_lcu_circuit(
    spec: DisplacementLCU,
    ancillas: Sequence[Wire],
    oscillator: Wire,
) -> HybridCircuit:
    """Return the full ``PREPARE -> SELECT -> UNPREPARE`` circuit."""

    wires = _validated_ancillas(spec, ancillas)
    return HybridCircuit(
        wires=wires + (oscillator,),
        operations=(build_prepare(spec, wires),)
        + build_select(spec, wires, oscillator)
        + (build_unprepare(spec, wires),),
        name="phase-space-lcu",
        metadata=(
            ("num_terms", spec.num_terms),
            ("num_ancillas", spec.num_ancillas),
            ("normalization", spec.normalization),
        ),
    )


def _validated_ancillas(spec: DisplacementLCU, ancillas: Sequence[Wire]) -> tuple[Wire, ...]:
    wires = tuple(ancillas)
    if len(wires) != spec.num_ancillas:
        raise ValueError(
            f"this LCU has {spec.num_terms} terms and needs {spec.num_ancillas} ancillas, "
            f"got {len(wires)}."
        )
    if any(wire.kind is not WireKind.QUBIT for wire in wires):
        raise ValueError("LCU ancillas must be qubit wires.")
    if len(set(wires)) != len(wires):
        raise ValueError("LCU ancillas must be distinct.")
    return wires


@dataclass(frozen=True)
class LCUResult:
    """The postselected outcome of one LCU application."""

    spec: DisplacementLCU
    pre_measurement_state: SparseThetaKet
    branch: MeasurementBranch
    success_probability: float
    accepted_state: SparseThetaKet
    destructive: bool

    @property
    def normalization(self) -> float:
        return self.spec.normalization

    def diagnostics(self) -> dict[str, Any]:
        return {
            "num_terms": self.spec.num_terms,
            "num_ancillas": self.spec.num_ancillas,
            "normalization": self.spec.normalization,
            "success_probability": self.success_probability,
            "coherent_components": int(self.branch.diagnostics["coherent_components"]),
            "cross_terms_preserved": bool(self.branch.diagnostics["cross_terms_preserved"]),
            "walsh_factor_count": len(self.spec.walsh_terms()),
            "phase_correction_applied": self.spec.needs_phase_correction(),
        }


def run_lcu(
    spec: DisplacementLCU,
    ancillas: Sequence[Wire],
    oscillator: Wire,
    *,
    initial: SparseThetaKet | None = None,
    destructive: bool = True,
    backend: ThetaReferenceBackend | None = None,
) -> LCUResult:
    """Execute the LCU and postselect every ancilla on ``|0>``.

    ``initial=None`` starts from vacuum.  Pass an explicit
    :class:`~qomb.hybrid.states.SparseThetaKet` (for example a squeezed or
    finite-energy GKP input) to apply ``A`` to that state instead.

    ``destructive=False`` keeps the ancillas, restored to ``|0^m>``, so the same
    wires can drive a further round.
    """

    wires = _validated_ancillas(spec, ancillas)
    engine = backend or ThetaReferenceBackend()
    program = HybridProgram(circuit=build_lcu_circuit(spec, wires, oscillator))
    if initial is None:
        result = engine.execute(program)
    else:
        result = engine.execute_from_state(program, initial)
    pre_measurement = result.final_state
    assert isinstance(pre_measurement, SparseThetaKet)

    branch = postselect_qubits(
        pre_measurement,
        wires,
        bases=("Z",) * len(wires),
        outcomes=(+1,) * len(wires),
        destructive=destructive,
    )
    return LCUResult(
        spec=spec,
        pre_measurement_state=pre_measurement,
        branch=branch,
        success_probability=float(branch.probability),
        accepted_state=branch.normalized_state(),
        destructive=destructive,
    )
