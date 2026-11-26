r"""Source-locked reproduction of Figure 27 of Liu *et al.*, arXiv:2407.10381v3.

*Hybrid Oscillator-Qubit Quantum Processors: Instruction Set Architectures,
Abstract Machine Models, and Applications*; PRX Quantum record
``10.1103/4rf7-9tfx``.

The circuit
-----------
::

    |0>      -- H -- .-------- -- H -- measure X or Z
                     |
    |vac>osc --------CD(alpha)-------- conditional oscillator state

with ``CD(alpha) = |0><0| D(+alpha) + |1><1| D(-alpha)``.  The joint state
before measurement is

``|Psi> = 1/2 |0>(|alpha>+|-alpha>) + 1/2 |1>(|alpha>-|-alpha>)``

giving the branch contract

===== ======= ============================ ==============================
Basis Outcome Conditional oscillator state Probability
===== ======= ============================ ==============================
X     +1      ``|+alpha>``                 ``1/2``
X     -1      ``|-alpha>``                 ``1/2``
Z     +1      even cat                     ``(1 + exp(-2|alpha|^2))/2``
Z     -1      odd cat                      ``(1 - exp(-2|alpha|^2))/2``
===== ======= ============================ ==============================

The journal screenshot repeats ``M_Z=+1`` in its odd-cat sentence.  That is a
caption typo: the circuit algebra, the panel labels, and the arXiv v3 caption
all give odd parity for ``M_Z=-1``.  Everything here is locked to the algebra.

Adopted parameters (declared, not extracted from the source)
------------------------------------------------------------
The paper does not state ``alpha``, the box, the grid resolution, the Fock
cutoff, the solver tolerance, or the display normalization.  This module adopts
``alpha=2`` for the main reproduction because the current Bosonic Qiskit cat
test uses that value, and additionally exercises ``alpha in {1.2, 1.4}`` so that
no single instance is overfitted.  The result is a reproduction of the
conditional states, probabilities, parity, and Wigner structure -- **not** a
pixel-exact match, because the source omits its plotting parameters.

This module builds the circuit from ordinary phase-space ISA operations.  It
never applies a precomputed cat-state primitive.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..backends.theta_reference import ThetaReferenceBackend
from ..ir import HybridCircuit, HybridProgram, SourceRef, Wire, mode, qubit
from ..measurements import MeasurementBranch, projective_measurement
from ..observables.wigner import WignerGridResult, wigner_grid
from ..operations import hadamard, z_conditioned_displacement
from ..referees import cat_wigner as ref
from ..states.sparse_theta import SparseThetaKet

FIG27_SOURCE = SourceRef(
    name="liu2026-prx-fig27",
    detail="Liu et al., Hybrid Oscillator-Qubit Quantum Processors, Figure 27",
    version="arXiv:2407.10381v3",
)

#: Adopted reproduction parameter; matches the Bosonic Qiskit cat test.
ADOPTED_ALPHA = 2.0

#: Secondary values, to show the contract is not overfitted to one instance.
SECONDARY_ALPHAS = (1.2, 1.4)

#: Deterministic one-mode characteristic probe set from the execution plan.
PROBE_AXIS = (-1.0, -0.5, 0.0, 0.5, 1.0)

ANCILLA: Wire = qubit("ancilla")
OSCILLATOR: Wire = mode("oscillator")

#: Panels in the order they are displayed.
PANELS: tuple[tuple[str, int, str], ...] = (
    ("X", +1, "coherent_plus"),
    ("X", -1, "coherent_minus"),
    ("Z", +1, "cat_even"),
    ("Z", -1, "cat_odd"),
)

PANEL_TITLES: dict[str, str] = {
    "coherent_plus": r"$M_X=+1$: $|{+}\alpha\rangle$",
    "coherent_minus": r"$M_X=-1$: $|{-}\alpha\rangle$",
    "cat_even": r"$M_Z=+1$: even cat",
    "cat_odd": r"$M_Z=-1$: odd cat",
}


def probe_set() -> np.ndarray:
    """Return ``B = {-1,-0.5,0,0.5,1}^2`` in canonical coordinates."""

    axis = np.asarray(PROBE_AXIS, dtype=float)
    x, p = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([x.ravel(), p.ravel()], axis=1)


def characteristic_cutoff_for(alpha: complex) -> float:
    """Return the adopted characteristic truncation radius.

    A cat's characteristic interference terms are centred on the separation of
    its two lobes rather than at the origin.  In the canonical ``hbar=1``
    convention ``D(alpha)`` displaces by ``sqrt(2)*alpha``, so the lobes sit at
    ``|beta|=2*sqrt(2)*|alpha|`` and ``|chi|`` decays like
    ``exp(-(|beta|-2*sqrt(2)*|alpha|)^2/4)`` -- a vacuum width of ``sqrt(2)`` in
    ``beta``.  ``sqrt(2)*(2|alpha|+8)`` therefore places the boundary eight
    vacuum widths beyond the interference ring.  This is a declared choice, and
    every request reports the ``|chi|`` actually discarded there so the choice
    is auditable rather than trusted.
    """

    return math.sqrt(2.0) * (2.0 * abs(complex(alpha)) + 8.0)


def build_fig27_circuit(
    alpha: complex,
    *,
    ancilla: Wire = ANCILLA,
    oscillator: Wire = OSCILLATOR,
) -> HybridCircuit:
    """Return ``H -> CD(alpha) -> H`` built from ordinary ISA constructors."""

    return HybridCircuit(
        wires=(ancilla, oscillator),
        operations=(
            hadamard(ancilla, source=FIG27_SOURCE),
            z_conditioned_displacement(ancilla, oscillator, alpha, source=FIG27_SOURCE),
            hadamard(ancilla, source=FIG27_SOURCE),
        ),
        name="liu2026-fig27",
        metadata=(("alpha", complex(alpha)), ("source", FIG27_SOURCE.version)),
    )


def build_fig27_program(alpha: complex, **kwargs: Any) -> HybridProgram:
    return HybridProgram(circuit=build_fig27_circuit(alpha, **kwargs))


def analytic_probability(alpha: complex, basis: str, outcome: int) -> float:
    """Return the source-contract branch probability."""

    suppression = math.exp(-2.0 * abs(complex(alpha)) ** 2)
    if basis == "X":
        return 0.5
    if basis == "Z":
        return (1.0 + outcome * suppression) / 2.0
    raise ValueError(f"Figure 27 measures X or Z, not {basis!r}.")


def analytic_state(alpha: complex, kind: str) -> ref.CoherentSuperposition:
    """Return the analytic conditional state for a panel kind."""

    return {
        "coherent_plus": lambda: ref.coherent_state(alpha),
        "coherent_minus": lambda: ref.coherent_state(-alpha),
        "cat_even": lambda: ref.cat_state(alpha, "even"),
        "cat_odd": lambda: ref.cat_state(alpha, "odd"),
    }[kind]()


@dataclass(frozen=True)
class Fig27Branch:
    """One conditional branch with its analytic comparison."""

    basis: str
    outcome: int
    kind: str
    label: str
    probability: float
    analytic_probability: float
    characteristic_max_error: float
    branch: MeasurementBranch
    wigner: WignerGridResult | None = None
    wigner_analytic_max_error: float | None = None
    wigner_parity_error: float | None = None

    @property
    def probability_error(self) -> float:
        return abs(self.probability - self.analytic_probability)

    def as_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "basis": self.basis,
            "outcome": self.outcome,
            "kind": self.kind,
            "label": self.label,
            "probability": self.probability,
            "analytic_probability": self.analytic_probability,
            "probability_absolute_error": self.probability_error,
            "characteristic_max_absolute_error_on_B": self.characteristic_max_error,
            "coherent_components": int(self.branch.diagnostics["coherent_components"]),
            "cross_terms_preserved": bool(self.branch.diagnostics["cross_terms_preserved"]),
        }
        if self.wigner is not None:
            record.update(
                {
                    "wigner_analytic_max_error": self.wigner_analytic_max_error,
                    "wigner_parity_at_origin": self.wigner.parity_at_origin(),
                    "wigner_parity_error": self.wigner_parity_error,
                    "wigner_integrated_mass": self.wigner.diagnostics["integrated_mass"],
                    "wigner_integrated_mass_error": self.wigner.diagnostics[
                        "integrated_mass_error"
                    ],
                    "wigner_max_imaginary_residue": self.wigner.diagnostics[
                        "max_imaginary_residue"
                    ],
                    "wigner_guarantee": self.wigner.guarantee.value,
                }
            )
        return record


@dataclass(frozen=True)
class Fig27Result:
    """The full native reproduction for one ``alpha``."""

    alpha: complex
    branches: tuple[Fig27Branch, ...]
    nonselective_xz_max_difference: float
    nonselective_analytic_max_error: float
    report_box: float
    telemetry: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def by_kind(self, kind: str) -> Fig27Branch:
        return next(branch for branch in self.branches if branch.kind == kind)

    @property
    def max_probability_error(self) -> float:
        return max(branch.probability_error for branch in self.branches)

    @property
    def max_characteristic_error(self) -> float:
        return max(branch.characteristic_max_error for branch in self.branches)

    @property
    def max_wigner_error(self) -> float | None:
        values = [
            b.wigner_analytic_max_error
            for b in self.branches
            if b.wigner_analytic_max_error is not None
        ]
        return max(values) if values else None

    @property
    def max_wigner_parity_error(self) -> float | None:
        values = [b.wigner_parity_error for b in self.branches if b.wigner_parity_error is not None]
        return max(values) if values else None

    @property
    def max_wigner_mass_error(self) -> float | None:
        values = [
            float(b.wigner.diagnostics["integrated_mass_error"])
            for b in self.branches
            if b.wigner is not None
        ]
        return max(values) if values else None

    @property
    def max_wigner_imaginary_residue(self) -> float | None:
        values = [
            float(b.wigner.diagnostics["max_imaginary_residue"])
            for b in self.branches
            if b.wigner is not None
        ]
        return max(values) if values else None


def execute_fig27(alpha: complex, *, backend: ThetaReferenceBackend | None = None) -> SparseThetaKet:
    """Run the Figure 27 circuit and return the joint pre-measurement state."""

    engine = backend or ThetaReferenceBackend()
    result = engine.execute(build_fig27_program(alpha))
    state = result.final_state
    assert isinstance(state, SparseThetaKet)
    return state


def run_fig27(
    alpha: complex = ADOPTED_ALPHA,
    *,
    with_wigner: bool = True,
    # The periodic box is +/- pi/dbeta, so dbeta carries the same sqrt(2) as the
    # cutoff: the box then covers the same physical region at the same cost.
    characteristic_spacing: float = 0.25 * math.sqrt(2.0),
    grid_points: int = 256,
    report_box: float = 6.0,
    characteristic_cutoff: float | None = None,
    backend: ThetaReferenceBackend | None = None,
) -> Fig27Result:
    """Execute Figure 27 natively and compare every branch to the oracle."""

    state = execute_fig27(alpha, backend=backend)
    probes = probe_set()
    cutoff = (
        characteristic_cutoff
        if characteristic_cutoff is not None
        else characteristic_cutoff_for(alpha)
    )

    branches: list[Fig27Branch] = []
    reconstructions: dict[str, np.ndarray] = {}
    for basis in ("X", "Z"):
        enumerated = projective_measurement(state, (ANCILLA,), bases=(basis,))
        total = np.zeros(probes.shape[0], dtype=complex)
        for branch in enumerated:
            if branch.subnormalized_state is not None:
                total += branch.subnormalized_state.characteristic_many(probes, normalize=False)
        reconstructions[basis] = total

        for branch in enumerated:
            kind = next(k for b, o, k in PANELS if b == basis and o == branch.outcome[0])
            expected = analytic_state(alpha, kind)
            conditional = branch.normalized_state()
            got = conditional.characteristic_many(probes, normalize=False)
            want = ref.characteristic(expected, probes)
            characteristic_error = float(np.max(np.abs(got - want)))

            wigner_result: WignerGridResult | None = None
            wigner_error: float | None = None
            parity_error: float | None = None
            if with_wigner:
                wigner_result = wigner_grid(
                    conditional,
                    characteristic_cutoff=cutoff,
                    characteristic_spacing=characteristic_spacing,
                    grid_points=grid_points,
                    report_box=report_box,
                )
                x, p = np.meshgrid(wigner_result.x, wigner_result.p, indexing="ij")
                analytic = ref.wigner(expected, x, p).real
                mask = (np.abs(x) <= report_box) & (np.abs(p) <= report_box)
                wigner_error = float(
                    np.max(np.abs(wigner_result.wigner[mask] - analytic[mask]))
                )
                # Photon parity is ``pi W(0,0)`` at hbar=1, matching
                # ``WignerGridResult.parity_at_origin``.
                expected_parity = math.pi * float(
                    ref.wigner(expected, np.zeros(1), np.zeros(1))[0].real
                )
                parity_error = abs(wigner_result.parity_at_origin() - expected_parity)

            branches.append(
                Fig27Branch(
                    basis=basis,
                    outcome=int(branch.outcome[0]),
                    kind=kind,
                    label=f"M_{basis}={'+1' if branch.outcome[0] > 0 else '-1'}",
                    probability=float(branch.probability),
                    analytic_probability=analytic_probability(alpha, basis, int(branch.outcome[0])),
                    characteristic_max_error=characteristic_error,
                    branch=branch,
                    wigner=wigner_result,
                    wigner_analytic_max_error=wigner_error,
                    wigner_parity_error=parity_error,
                )
            )

    nonselective_delta = float(np.max(np.abs(reconstructions["X"] - reconstructions["Z"])))
    analytic_mixture = 0.5 * (
        ref.characteristic(ref.coherent_state(alpha), probes)
        + ref.characteristic(ref.coherent_state(-alpha), probes)
    )
    nonselective_error = float(
        max(
            np.max(np.abs(reconstructions["X"] - analytic_mixture)),
            np.max(np.abs(reconstructions["Z"] - analytic_mixture)),
        )
    )

    ordered = {(b.basis, b.outcome): b for b in branches}
    branches_in_panel_order = tuple(ordered[(basis, outcome)] for basis, outcome, _ in PANELS)

    return Fig27Result(
        alpha=complex(alpha),
        branches=branches_in_panel_order,
        nonselective_xz_max_difference=nonselective_delta,
        nonselective_analytic_max_error=nonselective_error,
        report_box=float(report_box),
        telemetry=tuple(item.as_dict() for item in state.telemetry),
    )
