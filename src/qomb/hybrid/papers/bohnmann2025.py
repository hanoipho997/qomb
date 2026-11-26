r"""Source-locked reproduction of Bohnmann *et al.*, Figure 2.

*Bosonic quantum error correction with neutral atoms in optical dipole traps*,
Phys. Rev. A **111**, 022432 (2025); arXiv:2408.14251.

Figure 2 prepares a finite-energy GKP state from a squeezed vacuum by a
postselected linear combination of unitaries (LCU).  One round is the actual
hybrid circuit::

    ancilla |0> : -- H -- .------------- -- H -- postselect Z=+1
                          |
    oscillator  : S(r)|0> --CD(sqrt(pi/2))------ conditional oscillator state

with ``CD(alpha) = |0><0| D_R(+alpha) + |1><1| D_R(-alpha)``.  Working through
the two Hadamards, the ``Z=+1`` branch applies exactly the source Kraus operator

``K_0 = [D_B(-sqrt(pi)) + D_B(+sqrt(pi))]/2``

and after ``n`` accepted rounds

``K_0^n = 2^{-n} sum_j C(n,j) D_B((n-2j) sqrt(pi))``.

The state is a **coherent** superposition at every stage; it is never replaced
by a mixture.  Postselection here is non-destructive, which leaves the ancilla
in ``|0>`` and lets the same wire drive the next round.

Convention lock
---------------
The source uses ``[q,p]=i`` and ``D_B(lambda)``; the repository uses ``[X,P]=2i``
and ``D_R(alpha)``.  The load-bearing conversion is ``D_B(lambda) =
D_R(lambda/sqrt(2))``, applied once through
:func:`~qomb.hybrid.observables.gkp.paper_to_repo_displacement`.  In
particular the source's ``sqrt(pi)`` split is ``sqrt(pi/2)`` in the repository,
and passing ``sqrt(pi)`` straight to ``z_conditioned_displacement`` would be a
silent ``sqrt(2)`` error.

Source parameters
-----------------
``Delta = Delta_Z = 0.3``, hence ``r = -ln(0.3)``.  These are stated by the
source.  The initial squeezed vacuum has ``Delta_Z = 0.3`` and
``Delta_X = 1/Delta = 3.33...``.

Claim boundary
--------------
This module certifies the ideal harmonic-oscillator circuit.  The prepared
displacement-sum state approximates a finite GKP code state but is **not** the
number-filtered state ``exp(-Delta^2 n)|psi_L>``; the source's own
displaced-squeezed expansion carries ``O(Delta^4)``.  No neutral-atom pulse,
anharmonicity, noise, or fault-tolerance claim follows from it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..backends.theta_reference import ThetaReferenceBackend
from ..ir import HybridCircuit, HybridProgram, SourceRef, Wire, mode, qubit
from ..measurements import MeasurementBranch, postselect_qubits
from ..observables.gkp import (
    GKPSqueezingResult,
    characteristic_beta,
    effective_gkp_squeezing,
    gkp_logical_expectation,
    paper_to_repo_displacement,
)
from ..observables.wigner import WignerGridResult, wigner_grid
from ..operations import hadamard, squeeze, z_conditioned_displacement
from ..referees import displaced_squeezed as ref
from ..states.sparse_theta import (
    OscillatorThetaMixture,
    SparseThetaKet,
    SparseThetaLimits,
)

BOHNMANN_SOURCE = SourceRef(
    name="bohnmann2025-pra-fig2",
    detail=(
        "Bohnmann, Locher, Zeiher, Mueller, Bosonic quantum error correction "
        "with neutral atoms in optical dipole traps, Figure 2"
    ),
    version="arXiv:2408.14251 / Phys. Rev. A 111, 022432 (2025)",
)

#: Stated by the source.
SOURCE_DELTA = 0.3

#: The source's LCU split, as a *paper* displacement label.
SPLIT_LABEL_PAPER: complex = math.sqrt(math.pi) + 0.0j

ANCILLA: Wire = qubit("ancilla")
OSCILLATOR: Wire = mode("oscillator")

#: Deterministic probe set of *paper* displacement labels.  Contains zero, both
#: stabilizers, both logical operators, and off-axis points that no symmetry of
#: the state protects, so a missing Weyl phase cannot hide.
PROBE_LABELS_PAPER: tuple[complex, ...] = (
    0.0 + 0.0j,
    2.0 * math.sqrt(math.pi) + 0.0j,  # S_X
    2.0j * math.sqrt(math.pi),  # S_Z
    math.sqrt(math.pi) + 0.0j,  # X_L
    1.0j * math.sqrt(math.pi),  # Z_L
    0.37 + 0.61j,
    -0.83 + 0.29j,
    1.24 - 0.55j,
    -1.6 - 1.1j,
    0.5 * math.sqrt(math.pi) + 0.25j * math.sqrt(math.pi),
)


def _cutoff_pair(value: Any, name: str) -> tuple[float, float]:
    """Widen a scalar or pair cutoff to an explicit ``(cutoff_x, cutoff_p)``."""

    if isinstance(value, (tuple, list, np.ndarray)):
        pair = tuple(float(item) for item in value)
        if len(pair) != 2:
            raise ValueError(f"{name} must be a (cutoff_x, cutoff_p) pair or a scalar.")
        return pair
    scalar = float(value)
    return (scalar, scalar)


def squeezing_parameter(delta: float = SOURCE_DELTA) -> float:
    """Return the source squeezing ``r = -ln(Delta)``."""

    value = float(delta)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"delta must be positive and finite, got {delta!r}.")
    return -math.log(value)


def split_label_repo() -> complex:
    """Return the repository coherent label of the source's ``sqrt(pi)`` split."""

    return paper_to_repo_displacement(SPLIT_LABEL_PAPER)


def probe_betas() -> np.ndarray:
    """Return :data:`PROBE_LABELS_PAPER` as repository characteristic coordinates."""

    return np.asarray(
        [characteristic_beta(paper_to_repo_displacement(label)) for label in PROBE_LABELS_PAPER],
        dtype=float,
    )


def initial_state(
    delta: float = SOURCE_DELTA,
    *,
    ancilla: Wire = ANCILLA,
    oscillator: Wire = OSCILLATOR,
    backend: ThetaReferenceBackend | None = None,
) -> SparseThetaKet:
    """Return checkpoint ``(a)``: ``|0>`` tensor the squeezed vacuum ``S(r)|0>``."""

    circuit = HybridCircuit(
        wires=(ancilla, oscillator),
        operations=(squeeze(oscillator, squeezing_parameter(delta), source=BOHNMANN_SOURCE),),
        name="bohnmann2025-fig2-initial",
        metadata=(("delta", float(delta)), ("source", BOHNMANN_SOURCE.version)),
    )
    engine = backend or ThetaReferenceBackend()
    state = engine.execute(HybridProgram(circuit=circuit)).final_state
    assert isinstance(state, SparseThetaKet)
    return state


def build_split_circuit(
    ancilla: Wire = ANCILLA,
    oscillator: Wire = OSCILLATOR,
) -> HybridCircuit:
    """Return ``H -> CD(sqrt(pi/2))``, i.e. the round up to checkpoint ``(b)``."""

    return HybridCircuit(
        wires=(ancilla, oscillator),
        operations=(
            hadamard(ancilla, source=BOHNMANN_SOURCE),
            z_conditioned_displacement(
                ancilla, oscillator, split_label_repo(), source=BOHNMANN_SOURCE
            ),
        ),
        name="bohnmann2025-fig2-split",
        metadata=(("source", BOHNMANN_SOURCE.version),),
    )


def build_close_circuit(
    ancilla: Wire = ANCILLA,
    oscillator: Wire = OSCILLATOR,
) -> HybridCircuit:
    """Return the closing ``H`` that turns the split into the LCU."""

    return HybridCircuit(
        wires=(ancilla, oscillator),
        operations=(hadamard(ancilla, source=BOHNMANN_SOURCE),),
        name="bohnmann2025-fig2-close",
        metadata=(("source", BOHNMANN_SOURCE.version),),
    )


@dataclass(frozen=True)
class GKPRoundResult:
    """One postselected LCU round, with its intermediate states exposed."""

    split_state: SparseThetaKet
    pre_measurement_state: SparseThetaKet
    branch: MeasurementBranch
    conditional_probability: float
    accepted_state: SparseThetaKet

    @property
    def split_mixture(self) -> OscillatorThetaMixture:
        """Return the traced two-path mixture: checkpoint ``(b)`` of the round."""

        return self.split_state.trace_qubits()


def postselected_gkp_round(
    state: SparseThetaKet,
    ancilla: Wire = ANCILLA,
    oscillator: Wire = OSCILLATOR,
    *,
    backend: ThetaReferenceBackend | None = None,
) -> GKPRoundResult:
    r"""Run one round of the Figure 2 LCU and postselect ``Z=+1``.

    The round is executed in two stages so the pre-Hadamard split state -- the
    source's checkpoint ``(b)`` -- is observable rather than buried.  The
    postselection is non-destructive, so the returned ``accepted_state`` still
    carries the ancilla, restored to ``|0>``, and can be fed straight back in.

    Normalization is explicit: ``conditional_probability`` is the branch weight
    and ``accepted_state`` is the normalized conditional state.
    """

    engine = backend or ThetaReferenceBackend()
    split = engine.execute_from_state(
        HybridProgram(circuit=build_split_circuit(ancilla, oscillator)), state
    ).final_state
    assert isinstance(split, SparseThetaKet)
    pre_measurement = engine.execute_from_state(
        HybridProgram(circuit=build_close_circuit(ancilla, oscillator)), split
    ).final_state
    assert isinstance(pre_measurement, SparseThetaKet)

    branch = postselect_qubits(
        pre_measurement,
        (ancilla,),
        bases=("Z",),
        outcomes=(+1,),
        destructive=False,
    )
    return GKPRoundResult(
        split_state=split,
        pre_measurement_state=pre_measurement,
        branch=branch,
        conditional_probability=float(branch.probability),
        accepted_state=branch.normalized_state(),
    )


#: Characteristic step of the Figure 2 Wigner requests.  Every cutoff below is
#: an exact integer multiple of it, so each box edge lands on a sample and the
#: evaluated point counts are what the pilot measured -- writing the radii as
#: bare lengths instead leaves the last step to floating-point rounding.
WIGNER_SPACING: float = 0.2 * math.sqrt(2.0)


@dataclass(frozen=True)
class Fig2Config:
    """Declared inputs for the Figure 2 reproduction."""

    delta: float = SOURCE_DELTA
    rounds: int = 2
    imaginary_tolerance: float = 1e-9
    grid_half_width: float = 40.0
    grid_points: int = 400_001

    #: Wigner panels are opt-in: they cost ~1 minute per checkpoint and are not
    #: needed by the squeezing/probability contract.
    with_wigner: bool = False
    #: Declared discretization, as an ANISOTROPIC ``(cutoff_x, cutoff_p)`` pair.
    #: Chosen from a measured pilot, not from Figure 27's cat rule: at Delta=0.3
    #: the characteristic is a long thin ridge.  The two axes are truncated on
    #: their own decay, which is measured:
    #:
    #: * ``beta_X`` is slow: |chi| is still 1.1e-2 at |beta_X|=10 sqrt(2)=14.14
    #:   and reaches 1.5e-8 at 20 sqrt(2)=28.28.  This axis sets the truncation
    #:   error.
    #: * ``beta_P`` is fast, but NOT monotone -- it is a GKP comb with peaks at
    #:   multiples of 2 sqrt(pi)=3.545: 1.0 at 0, 0.667 at 3.5, 0.167 at 7.1,
    #:   then 1e-16 at 10.6.  The cutoff must clear the 7.1 peak, so
    #:   7 sqrt(2)=9.899 -- where |chi|=5e-11, some 300x stricter than the X
    #:   face already discards.  A naive Gaussian-envelope estimate suggests
    #:   ~5.4 and would cut through the 7.1 peak; do not shrink this without
    #:   rerunning the comb scan.
    #:
    #: Every radius above is a beta-space length and so carries the sqrt(2) of
    #: the canonical hbar=1 convention; the spacing carries it too, which holds
    #: the point counts exactly where the pilot measured them.  Rectangular
    #: truncation therefore costs nothing in accuracy and takes K from 40401 to
    #: 14271, under the library's stock 16384 default.
    wigner_cutoff: tuple[float, float] = (100 * WIGNER_SPACING, 35 * WIGNER_SPACING)
    wigner_spacing: float = WIGNER_SPACING
    wigner_grid_points: int = 256
    wigner_report_box: float = 8.0 / math.sqrt(2.0)
    #: Separate refined rerun for the convergence gate.  Same spacing and grid
    #: points, so dr is unchanged and the two runs land on identical physical
    #: grids and can be differenced directly, with no interpolation.  The X box
    #: is enlarged 20 -> 25 sqrt(2) (discarding 6e-13 instead of 1.5e-8); P
    #: already discards 5e-11 and is not the limiting axis, so it is held fixed.
    wigner_refined_cutoff: tuple[float, float] = (125 * WIGNER_SPACING, 35 * WIGNER_SPACING)

    #: The refined rerun deliberately evaluates a LARGER box (K=17821) and is the
    #: only request that still exceeds the stock 16384 default.  Its enlargement
    #: is declared here, measured, per request, and reported -- never raised
    #: globally.  The production panels need no override at all and are given the
    #: library default; see wigner_limits.  Shrinking the refined box to fit the
    #: default would be tuning a convergence gate to a resource budget.
    wigner_refined_max_query_points: int = 20_000

    def __post_init__(self) -> None:
        if int(self.rounds) < 1:
            raise ValueError("rounds must be at least one.")
        if float(self.delta) <= 0.0:
            raise ValueError("delta must be positive.")
        # A scalar is a legitimate square box, exactly as for wigner_grid; this
        # config must not be stricter than the API it feeds.  Both are widened
        # to pairs here so every consumer downstream can index them.
        production = _cutoff_pair(self.wigner_cutoff, "wigner_cutoff")
        refined = _cutoff_pair(self.wigner_refined_cutoff, "wigner_refined_cutoff")
        if any(r < p for r, p in zip(refined, production)):
            raise ValueError(
                "the refined cutoff must not shrink either axis of the production cutoff."
            )
        if refined == production:
            raise ValueError("the refined cutoff must exceed the production cutoff.")
        object.__setattr__(self, "wigner_cutoff", production)
        object.__setattr__(self, "wigner_refined_cutoff", refined)

    @property
    def source_parameters(self) -> dict[str, Any]:
        return {
            "delta": float(self.delta),
            "delta_is_source_stated": True,
            "squeezing_parameter_r": squeezing_parameter(self.delta),
            "split_label_paper": str(SPLIT_LABEL_PAPER),
            "split_label_repo": str(split_label_repo()),
        }


@dataclass(frozen=True)
class WignerComparison:
    """A native Wigner panel judged against the closed-form referee."""

    key: str
    result: WignerGridResult
    referee: np.ndarray
    max_absolute_error: float
    relative_l1_error: float
    max_imaginary_residue: float
    report_box: float
    native_report_box_mass: float
    referee_report_box_mass: float
    referee_full_domain_mass_error: float
    refined_max_difference: float | None
    evaluated_points: int
    pair_contractions_per_point: int
    work_units: int
    raw_theta_components: int
    coalesced_theta_components: int
    raw_pair_contractions_per_point: int

    @property
    def report_box_mass_difference(self) -> float:
        return abs(self.native_report_box_mass - self.referee_report_box_mass)

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.key,
            "raw_theta_components": self.raw_theta_components,
            "coalesced_theta_components": self.coalesced_theta_components,
            "raw_pair_contractions_per_point": self.raw_pair_contractions_per_point,
            "max_absolute_error_vs_referee": self.max_absolute_error,
            "relative_l1_error_vs_referee": self.relative_l1_error,
            "max_imaginary_residue": self.max_imaginary_residue,
            "report_box": self.report_box,
            "native_report_box_mass": self.native_report_box_mass,
            "referee_report_box_mass": self.referee_report_box_mass,
            "report_box_mass_difference": self.report_box_mass_difference,
            "referee_full_domain_mass_error": self.referee_full_domain_mass_error,
            "refined_rerun_max_difference": self.refined_max_difference,
            "evaluated_characteristic_points_K": self.evaluated_points,
            "pair_contractions_per_point_P": self.pair_contractions_per_point,
            "work_units_K_times_P": self.work_units,
            "discretization": self.result.discretization.as_dict(),
            "guarantee": self.result.guarantee.value,
            "characteristic_boundary_max_modulus": self.result.diagnostics[
                "characteristic_boundary_max_modulus"
            ],
            "wigner_box_edge_max_modulus": self.result.diagnostics[
                "wigner_box_edge_max_modulus"
            ],
            "integrated_mass": self.result.diagnostics["integrated_mass"],
            "integrated_mass_note": self.result.diagnostics["integrated_mass_note"],
            "builtin_doubled_spacing_delta": self.result.diagnostics[
                "convergence_spacing_max_delta"
            ],
            "builtin_doubled_spacing_note": (
                "deliberately degraded diagnostic; recorded as a warning witness, "
                "not applied as a production-convergence gate"
            ),
        }


def wigner_limits(settings: Fig2Config) -> SparseThetaLimits | None:
    r"""Return the production Wigner panels' query limits: the library default.

    Returns ``None``, meaning "use the state's own policy".  Since the cutoff
    became anisotropic the production request evaluates ``K=14271`` points,
    inside the stock ``max_query_points=16384``, so **no enlargement is declared
    for the panels**.  Work is ~128k against a 10M default and never binds.

    This used to return an enlarged limit because a *square* truncation was
    sized by the slow ``beta_X`` axis and forced ``K ~ 40k``.  Truncating each
    axis on its own decay removed the wasted evaluations rather than the budget.

    Only the deliberately-enlarged convergence rerun still needs a declaration;
    see :func:`wigner_refined_limits`.
    """

    return None


def wigner_refined_limits(settings: Fig2Config) -> SparseThetaLimits:
    r"""Return the declared limits for the refined convergence rerun.

    The rerun enlarges the ``beta_X`` box 20 -> 25 on purpose, to witness that
    the answer does not move; that costs ``K=17821``, past the stock ``16384``.
    The enlargement is measured, declared per request, and reported -- never
    raised globally.  Shrinking the refined box until it fit the default would
    be tuning a convergence gate to a resource budget, so it is not done.
    """

    return SparseThetaLimits(
        max_query_points=int(settings.wigner_refined_max_query_points)
    )


def _wigner_comparison(
    key: str,
    state: SparseThetaKet | OscillatorThetaMixture,
    referee: ref.DisplacedSqueezedEnsemble | ref.EnsembleMixture,
    settings: Fig2Config,
) -> WignerComparison:
    """Return the native Wigner panel and its referee verdict.

    ``wigner_grid`` performs its own fail-before-contraction preflight against
    the limits handed to it, and reports the ``K``/``P``/``work`` it will
    actually pay after exact coalescing, so this function neither duplicates the
    check nor estimates the cost itself.
    """

    result = wigner_grid(
        state,
        characteristic_cutoff=settings.wigner_cutoff,
        characteristic_spacing=settings.wigner_spacing,
        grid_points=settings.wigner_grid_points,
        report_box=settings.wigner_report_box,
        limits=wigner_limits(settings),
    )
    preflight = result.diagnostics["resource_preflight"]
    k = int(preflight["query_points_K"])
    pairs = int(preflight["pair_contractions_per_point_P"])
    work = int(preflight["work_units"])

    x, p = np.meshgrid(result.x, result.p, indexing="ij")
    want = np.asarray(referee.wigner_repo(x, p, normalize=True))
    box = float(settings.wigner_report_box)
    mask = (np.abs(x) <= box) & (np.abs(p) <= box)

    difference = np.abs(result.wigner[mask] - want[mask].real)
    max_error = float(np.max(difference))
    reference_l1 = float(np.sum(np.abs(want[mask].real)))
    relative_l1 = float(np.sum(difference) / reference_l1) if reference_l1 > 0.0 else float("inf")

    cell = result.discretization.grid_spacing ** 2
    native_mass = float(np.sum(result.wigner[mask]) * cell)
    referee_mass = float(np.sum(want[mask].real) * cell)

    # The referee's own full-domain normalization, on a domain wide enough to
    # hold the Delta=0.3 state's long P tail: sigma_P = 1/Delta = 3.33.
    wide = np.linspace(-30.0, 30.0, 1501)
    wide_x, wide_p = np.meshgrid(wide, wide, indexing="ij")
    wide_values = np.asarray(referee.wigner_repo(wide_x, wide_p, normalize=True)).real
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    referee_full_mass = float(trapezoid(trapezoid(wide_values, wide, axis=1), wide))

    # Separate refined rerun at a larger cutoff.  Spacing and grid points are
    # unchanged, so dr is identical and the two panels share a physical grid
    # exactly; the difference needs no interpolation.
    refined_difference: float | None = None
    span = 0.5 * settings.wigner_grid_points * settings.wigner_spacing
    if max(settings.wigner_refined_cutoff) <= span:
        refined = wigner_grid(
            state,
            characteristic_cutoff=settings.wigner_refined_cutoff,
            characteristic_spacing=settings.wigner_spacing,
            grid_points=settings.wigner_grid_points,
            report_box=settings.wigner_report_box,
            convergence=False,
            limits=wigner_refined_limits(settings),
        )
        refined_difference = float(np.max(np.abs(refined.wigner[mask] - result.wigner[mask])))

    return WignerComparison(
        key=key,
        result=result,
        referee=np.asarray(want.real, dtype=float),
        max_absolute_error=max_error,
        relative_l1_error=relative_l1,
        max_imaginary_residue=float(result.diagnostics["max_imaginary_residue"]),
        report_box=box,
        native_report_box_mass=native_mass,
        referee_report_box_mass=referee_mass,
        referee_full_domain_mass_error=abs(referee_full_mass - 1.0),
        refined_max_difference=refined_difference,
        evaluated_points=k,
        pair_contractions_per_point=pairs,
        work_units=work,
        raw_theta_components=int(preflight["raw_theta_components"]),
        coalesced_theta_components=int(preflight["coalesced_theta_components"]),
        raw_pair_contractions_per_point=int(preflight["raw_pair_contractions_per_point"]),
    )


@dataclass(frozen=True)
class Fig2Checkpoint:
    """One source checkpoint with native values and referee comparisons."""

    key: str
    label: str
    description: str
    rounds_completed: int
    is_coherent: bool
    delta_x: GKPSqueezingResult
    delta_z: GKPSqueezingResult
    referee_delta_x: float
    referee_delta_z: float
    cumulative_probability: float
    referee_cumulative_probability: float
    characteristic_max_error: float
    conditional_probability: float | None = None
    referee_conditional_probability: float | None = None
    logical_z_expectation: complex | None = None
    grid_delta_x: float | None = None
    component_count: int | None = None
    #: Components remaining after the exact Gaussian coalescing identity.  Kept
    #: beside the raw count, never in place of it: the reduction is auditable
    #: only while both numbers survive.
    coalesced_component_count: int | None = None
    #: The checkpoint state itself, for plotting and further queries.  Excluded
    #: from :meth:`as_dict` because a report is a record, not a state dump.
    state: SparseThetaKet | OscillatorThetaMixture | None = None
    #: The independent referee for this checkpoint, on the same footing.
    referee: ref.DisplacedSqueezedEnsemble | ref.EnsembleMixture | None = None
    #: Present only when Wigner panels were requested.
    wigner: WignerComparison | None = None

    @property
    def delta_x_error(self) -> float:
        return abs(self.delta_x.delta - self.referee_delta_x)

    @property
    def delta_z_error(self) -> float:
        return abs(self.delta_z.delta - self.referee_delta_z)

    @property
    def cumulative_probability_error(self) -> float:
        return abs(self.cumulative_probability - self.referee_cumulative_probability)

    @property
    def conditional_probability_error(self) -> float | None:
        if self.conditional_probability is None or self.referee_conditional_probability is None:
            return None
        return abs(self.conditional_probability - self.referee_conditional_probability)

    def as_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "rounds_completed": self.rounds_completed,
            "is_coherent_superposition": self.is_coherent,
            "delta_x": self.delta_x.delta,
            "delta_z": self.delta_z.delta,
            "referee_delta_x": self.referee_delta_x,
            "referee_delta_z": self.referee_delta_z,
            "delta_x_absolute_error": self.delta_x_error,
            "delta_z_absolute_error": self.delta_z_error,
            "cumulative_probability": self.cumulative_probability,
            "referee_cumulative_probability": self.referee_cumulative_probability,
            "cumulative_probability_absolute_error": self.cumulative_probability_error,
            "characteristic_max_absolute_error_on_probe_set": self.characteristic_max_error,
            "stabilizer_x": self.delta_x.as_dict(),
            "stabilizer_z": self.delta_z.as_dict(),
        }
        if self.conditional_probability is not None:
            record["conditional_probability"] = self.conditional_probability
            record["referee_conditional_probability"] = self.referee_conditional_probability
            record["conditional_probability_absolute_error"] = self.conditional_probability_error
        if self.logical_z_expectation is not None:
            record["logical_z_expectation_real"] = float(self.logical_z_expectation.real)
            record["logical_z_expectation_imag"] = float(self.logical_z_expectation.imag)
        if self.grid_delta_x is not None:
            record["grid_referee_delta_x"] = self.grid_delta_x
            record["grid_referee_delta_x_absolute_error"] = abs(self.delta_x.delta - self.grid_delta_x)
        if self.component_count is not None:
            record["theta_components"] = self.component_count
            record["raw_theta_components"] = self.component_count
        if self.coalesced_component_count is not None:
            record["coalesced_theta_components"] = self.coalesced_component_count
        if self.wigner is not None:
            record["wigner"] = self.wigner.as_dict()
        return record


@dataclass(frozen=True)
class Fig2Result:
    """The full Figure 2 reproduction."""

    config: Fig2Config
    checkpoints: tuple[Fig2Checkpoint, ...]
    endpoint_labels_paper: tuple[complex, ...]
    endpoint_coefficients: tuple[complex, ...]
    endpoint_ratio: tuple[float, ...]
    telemetry: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def by_key(self, key: str) -> Fig2Checkpoint:
        return next(checkpoint for checkpoint in self.checkpoints if checkpoint.key == key)

    @property
    def max_delta_x_error(self) -> float:
        return max(checkpoint.delta_x_error for checkpoint in self.checkpoints)

    @property
    def max_delta_z_error(self) -> float:
        return max(checkpoint.delta_z_error for checkpoint in self.checkpoints)

    @property
    def max_characteristic_error(self) -> float:
        return max(checkpoint.characteristic_max_error for checkpoint in self.checkpoints)

    @property
    def wigner_panels(self) -> tuple[WignerComparison, ...]:
        return tuple(
            checkpoint.wigner for checkpoint in self.checkpoints if checkpoint.wigner is not None
        )

    @property
    def max_wigner_error(self) -> float | None:
        panels = self.wigner_panels
        return max(panel.max_absolute_error for panel in panels) if panels else None

    @property
    def max_wigner_relative_l1(self) -> float | None:
        panels = self.wigner_panels
        return max(panel.relative_l1_error for panel in panels) if panels else None

    @property
    def max_wigner_imaginary_residue(self) -> float | None:
        panels = self.wigner_panels
        return max(panel.max_imaginary_residue for panel in panels) if panels else None

    @property
    def max_wigner_refined_difference(self) -> float | None:
        values = [
            panel.refined_max_difference
            for panel in self.wigner_panels
            if panel.refined_max_difference is not None
        ]
        return max(values) if values else None

    @property
    def max_wigner_report_box_mass_difference(self) -> float | None:
        panels = self.wigner_panels
        return max(panel.report_box_mass_difference for panel in panels) if panels else None

    @property
    def max_referee_full_domain_mass_error(self) -> float | None:
        panels = self.wigner_panels
        return max(panel.referee_full_domain_mass_error for panel in panels) if panels else None

    @property
    def max_probability_error(self) -> float:
        values = [checkpoint.cumulative_probability_error for checkpoint in self.checkpoints]
        values.extend(
            error
            for error in (
                checkpoint.conditional_probability_error for checkpoint in self.checkpoints
            )
            if error is not None
        )
        return max(values)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": {
                "name": BOHNMANN_SOURCE.name,
                "detail": BOHNMANN_SOURCE.detail,
                "version": BOHNMANN_SOURCE.version,
            },
            "source_parameters": self.config.source_parameters,
            "checkpoints": [checkpoint.as_dict() for checkpoint in self.checkpoints],
            "endpoints": {
                "labels_paper_q": [float(value.real) for value in self.endpoint_labels_paper],
                "coefficients": [float(value.real) for value in self.endpoint_coefficients],
                "ratio": list(self.endpoint_ratio),
            },
            "max_delta_x_absolute_error": self.max_delta_x_error,
            "max_delta_z_absolute_error": self.max_delta_z_error,
            "max_characteristic_absolute_error": self.max_characteristic_error,
            "max_probability_absolute_error": self.max_probability_error,
        }


def _characteristic_error(
    state: SparseThetaKet | OscillatorThetaMixture,
    referee: ref.DisplacedSqueezedEnsemble | ref.EnsembleMixture,
) -> float:
    """Return the max ``|native - referee|`` over the declared probe set."""

    betas = probe_betas()
    native = np.asarray(
        [complex(state.characteristic(beta, normalize=True)) for beta in betas], dtype=complex
    )
    want = np.asarray(
        [complex(referee.expectation(label)) for label in PROBE_LABELS_PAPER], dtype=complex
    )
    return float(np.max(np.abs(native - want)))


def _component_counts(
    state: SparseThetaKet | OscillatorThetaMixture,
) -> tuple[int, int]:
    """Return ``(raw, coalesced)`` coherent component counts for a checkpoint.

    Both state types expose ``branches`` and the exact coalescing identity, so
    one helper serves the kets ``(a)``/``(c_k)`` and the traced mixture ``(b)``.
    Counting the coalesced value here -- rather than asserting it in the driver
    -- keeps the report's reduction claim measured rather than declared.

    ``SparseThetaKet`` coalesces *in place* (its operations all commit to
    ``self``), while the frozen mixture returns a new object.  The ket is copied
    first, so counting a checkpoint never mutates it or appends telemetry to it.
    """

    raw = sum(len(s.components) for s in state.branches.values())
    source = state.copy() if isinstance(state, SparseThetaKet) else state
    compact = source.coalesce_exact_gaussian_components()
    coalesced = sum(len(s.components) for s in compact.branches.values())
    return int(raw), int(coalesced)


def _squeezing_pair(
    state: SparseThetaKet | OscillatorThetaMixture,
    tolerance: float,
) -> tuple[GKPSqueezingResult, GKPSqueezingResult]:
    return (
        effective_gkp_squeezing(state, "X", imaginary_tolerance=tolerance),
        effective_gkp_squeezing(state, "Z", imaginary_tolerance=tolerance),
    )


def run_fig2(config: Fig2Config | None = None) -> Fig2Result:
    """Execute Figure 2 natively and compare every checkpoint to the referee.

    Returns the ``(a)``, ``(b)``, and ``(c_k)`` checkpoints of the source, each
    carrying its native value, the independent closed-form referee value, and
    the characteristic error over the declared probe set.
    """

    settings = config or Fig2Config()
    delta = float(settings.delta)
    tolerance = float(settings.imaginary_tolerance)
    backend = ThetaReferenceBackend()

    checkpoints: list[Fig2Checkpoint] = []

    # ---------------------------------------------------------- checkpoint (a)
    state = initial_state(delta, backend=backend)
    referee_a = ref.squeezed_vacuum(delta)
    delta_x, delta_z = _squeezing_pair(state, tolerance)
    grid_a = ref.GridWavefunction(
        referee_a, half_width=settings.grid_half_width, points=settings.grid_points
    )
    raw_a, coalesced_a = _component_counts(state)
    checkpoints.append(
        Fig2Checkpoint(
            key="a",
            label="(a) squeezed vacuum",
            description="S(r)|0> with r=-ln(Delta); the LCU input.",
            rounds_completed=0,
            is_coherent=True,
            delta_x=delta_x,
            delta_z=delta_z,
            referee_delta_x=referee_a.effective_squeezing("X"),
            referee_delta_z=referee_a.effective_squeezing("Z"),
            cumulative_probability=1.0,
            referee_cumulative_probability=ref.cumulative_success_probability(0, delta),
            characteristic_max_error=_characteristic_error(state, referee_a),
            grid_delta_x=grid_a.effective_squeezing("X"),
            component_count=raw_a,
            coalesced_component_count=coalesced_a,
            state=state,
            referee=referee_a,
        )
    )

    # ------------------------------------------------------------- the rounds
    cumulative = 1.0
    for index in range(1, int(settings.rounds) + 1):
        round_result = postselected_gkp_round(state, backend=backend)

        # Checkpoint (b): only the first round's split is a source panel, but the
        # traced mixture is recorded for every round because it is the one place
        # where coherence is genuinely absent and that is worth witnessing.
        if index == 1:
            mixture = round_result.split_mixture
            referee_b = ref.split_paths_mixture(delta)
            mixture_x, mixture_z = _squeezing_pair(mixture, tolerance)
            raw_b, coalesced_b = _component_counts(mixture)
            checkpoints.append(
                Fig2Checkpoint(
                    key="b",
                    label="(b) traced split, pre-Hadamard",
                    description=(
                        "Oscillator reduced state after the controlled split but before "
                        "the closing Hadamard and postselection: an incoherent mixture "
                        "of the two ancilla paths, still with Delta_X = 1/Delta."
                    ),
                    rounds_completed=0,
                    is_coherent=False,
                    delta_x=mixture_x,
                    delta_z=mixture_z,
                    referee_delta_x=referee_b.effective_squeezing("X"),
                    referee_delta_z=referee_b.effective_squeezing("Z"),
                    cumulative_probability=1.0,
                    referee_cumulative_probability=1.0,
                    characteristic_max_error=_characteristic_error(mixture, referee_b),
                    component_count=raw_b,
                    coalesced_component_count=coalesced_b,
                    state=mixture,
                    referee=referee_b,
                )
            )

        cumulative *= round_result.conditional_probability
        state = round_result.accepted_state
        referee_c = ref.lcu_state(index, delta)
        referee_previous = ref.cumulative_success_probability(index - 1, delta)
        referee_cumulative = ref.cumulative_success_probability(index, delta)
        delta_x, delta_z = _squeezing_pair(state, tolerance)
        grid_c = ref.GridWavefunction(
            referee_c, half_width=settings.grid_half_width, points=settings.grid_points
        )
        raw_c, coalesced_c = _component_counts(state)
        checkpoints.append(
            Fig2Checkpoint(
                key=f"c{index}",
                label=f"(c{index}) accepted round {index}",
                description=(
                    f"Coherent K_0^{index} S(r)|0>, normalized; "
                    f"{'|1_L>' if index % 2 else '|0_L>'}-type."
                ),
                rounds_completed=index,
                is_coherent=True,
                delta_x=delta_x,
                delta_z=delta_z,
                referee_delta_x=referee_c.effective_squeezing("X"),
                referee_delta_z=referee_c.effective_squeezing("Z"),
                cumulative_probability=cumulative,
                referee_cumulative_probability=referee_cumulative,
                characteristic_max_error=_characteristic_error(state, referee_c),
                conditional_probability=round_result.conditional_probability,
                referee_conditional_probability=referee_cumulative / referee_previous,
                logical_z_expectation=gkp_logical_expectation(state, "Z"),
                grid_delta_x=grid_c.effective_squeezing("X"),
                component_count=raw_c,
                coalesced_component_count=coalesced_c,
                state=state,
                referee=referee_c,
            )
        )

    if settings.with_wigner:
        checkpoints = [
            replace(
                checkpoint,
                wigner=_wigner_comparison(
                    checkpoint.key, checkpoint.state, checkpoint.referee, settings
                ),
            )
            for checkpoint in checkpoints
        ]

    endpoints = ref.lcu_state(int(settings.rounds), delta)
    smallest = min(abs(value) for value in endpoints.coefficients)
    return Fig2Result(
        config=settings,
        checkpoints=tuple(checkpoints),
        endpoint_labels_paper=endpoints.shifts,
        endpoint_coefficients=endpoints.coefficients,
        endpoint_ratio=tuple(abs(value) / smallest for value in endpoints.coefficients),
        telemetry=tuple(item.as_dict() for item in state.telemetry),
    )
