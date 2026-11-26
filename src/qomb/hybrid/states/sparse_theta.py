"""Sparse computational-basis qubits with coherent theta superpositions.

The represented joint ket is

``|Psi> = sum_b |b> tensor sum_r c[b, r] |theta[b, r]>``.

The computational bitstring ``b`` is stored as an integer.  Its most
significant bit corresponds to the first wire in ``qubit_wires``, matching the
matrix basis convention used by :class:`~qomb.hybrid.ir.QubitUnitary`.
No approximate branch or component pruning is performed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...gates import rotation
from ...native import logsumexp_complex_flat
from ...state import GKPThetaState
from ..contracts import Availability, HybridExecutionError
from ..ir import AffineGaussian, QubitUnitary, Wire, WireKind, ZControlledGaussian
from .cross_marginal import cross_gaussian_comb_q_marginal_log


def _cross_theta_log(
    bra: GKPThetaState,
    ket: GKPThetaState,
    beta_qqpp: np.ndarray | None,
) -> complex:
    """Narrow lazy bridge to the existing native cross-theta contraction."""

    # Keep the coherent-state layer independent of Kerr-frame construction.
    # The imported function is the repo's existing generic pure-comb cross
    # contraction and supports the affine descendants used by this backend.
    from ...kerr_frames import cross_gaussian_comb_log

    return complex(cross_gaussian_comb_log(bra.descriptor, ket.descriptor, beta_qqpp))


def _log_weight(value: complex) -> complex:
    value = complex(value)
    if value == 0.0:
        return -np.inf + 0.0j
    return math.log(abs(value)) + 1.0j * float(np.angle(value))


def _stable_sum_from_logs(log_terms: Sequence[complex]) -> complex:
    if not log_terms:
        return 0.0 + 0.0j
    log_value = logsumexp_complex_flat(np.asarray(log_terms, dtype=complex))
    if np.isneginf(log_value.real):
        return 0.0 + 0.0j
    return complex(np.exp(log_value))


def _stable_vector_sum_from_logs(log_terms: Sequence[np.ndarray], size: int) -> np.ndarray:
    if not log_terms:
        return np.zeros(int(size), dtype=complex)
    values = np.stack(tuple(np.asarray(term, dtype=complex) for term in log_terms), axis=0)
    shifts = np.max(values.real, axis=0)
    scaled = np.sum(np.exp(values - shifts[None, :]), axis=0)
    out = np.zeros(values.shape[1], dtype=complex)
    nonzero = scaled != 0.0
    out[nonzero] = np.exp(
        shifts[nonzero]
        + np.log(np.abs(scaled[nonzero]))
        + 1.0j * np.angle(scaled[nonzero])
    )
    return out


def _is_label_free_pure_gaussian(state: GKPThetaState) -> bool:
    """Return whether ``state`` is an unlabelled, unpinned pure Gaussian.

    This is deliberately the narrowest possible eligibility test for exact
    coalescing.  A descriptor carrying comb labels (``Xi``/``ell``/``Q``), a
    nonempty ``kmax``, or any pin is *not* eligible: two such descriptors can be
    structurally different yet semantically equal (or vice versa), and no
    canonicalization for them has been proven here.  Ineligible components are
    passed through untouched rather than merged.
    """

    descriptor = state.descriptor
    return (
        np.asarray(descriptor.Xi).shape[1] == 0
        and np.asarray(descriptor.ell).size == 0
        and np.asarray(descriptor.Q).size == 0
        and tuple(descriptor.kmax) == ()
        and not descriptor.pins
    )


def _same_gaussian_descriptor(left: GKPThetaState, right: GKPThetaState) -> bool:
    """Return exact structural equality of two Gaussian descriptors.

    Every array is compared with :func:`numpy.array_equal` and every scalar with
    ``==``: no tolerance, no rounding, no hashed key.  Near-equal descriptors
    must not merge, because merging them would silently turn a distinct physical
    endpoint into a fabricated one.

    The scalar exponent ``c`` is deliberately excluded -- it is a per-component
    normalization that the caller absorbs into the coherent coefficient, so two
    descriptors differing only in ``c`` denote the same Gaussian.
    """

    a, b = left.descriptor, right.descriptor
    return (
        np.array_equal(a.a, b.a)
        and np.array_equal(a.Xi, b.Xi)
        and np.array_equal(a.V, b.V)
        and np.array_equal(a.ell, b.ell)
        and np.array_equal(a.Q, b.Q)
        and tuple(a.kmax) == tuple(b.kmax)
        and a.pins == b.pins
        and float(a.hbar) == float(b.hbar)
    )


def _validated_marginal_points(points: Sequence[float]) -> np.ndarray:
    axis = np.asarray(points, dtype=float)
    if axis.ndim != 1 or axis.size < 2 or not np.all(np.isfinite(axis)):
        raise ValueError("marginal points must contain at least two finite values.")
    if np.any(np.diff(axis) <= 0.0):
        raise ValueError("marginal points must be strictly increasing.")
    return axis


@dataclass(frozen=True)
class ThetaComponent:
    """One copied pure-theta descriptor with a coherent coefficient."""

    coefficient: complex
    state: GKPThetaState | Any

    def __post_init__(self) -> None:
        coefficient = complex(self.coefficient)
        if not np.isfinite(coefficient.real) or not np.isfinite(coefficient.imag):
            raise ValueError("theta component coefficient must be finite.")
        if isinstance(self.state, GKPThetaState):
            state = self.state.copy()
        else:
            try:
                state = GKPThetaState.from_descriptor(self.state)
            except (AttributeError, TypeError, ValueError) as exc:
                raise TypeError("state must be a GKPThetaState or native pure-comb descriptor.") from exc
        object.__setattr__(self, "coefficient", coefficient)
        object.__setattr__(self, "state", state)

    def copy(self, *, coefficient: complex | None = None) -> ThetaComponent:
        return ThetaComponent(self.coefficient if coefficient is None else coefficient, self.state)


@dataclass(frozen=True)
class ThetaSuperposition:
    """Finite coherent sum of theta descriptors within one qubit branch."""

    components: tuple[ThetaComponent, ...]

    def __post_init__(self) -> None:
        copied = tuple(
            component.copy()
            for component in tuple(self.components)
            if complex(component.coefficient) != 0.0
        )
        if not copied:
            raise ValueError("a theta superposition needs at least one nonzero component.")
        modes = copied[0].state.num_modes
        if any(component.state.num_modes != modes for component in copied):
            raise ValueError("all theta components in a superposition must have the same mode count.")
        object.__setattr__(self, "components", copied)

    @property
    def num_modes(self) -> int:
        return self.components[0].state.num_modes

    @property
    def implicit_ket_terms(self) -> int:
        return int(sum(component.state.implicit_ket_terms for component in self.components))

    @property
    def implicit_doubled_terms(self) -> int:
        return int(sum(component.state.implicit_doubled_terms for component in self.components))

    def copy(self) -> ThetaSuperposition:
        return ThetaSuperposition(self.components)

    def coalesce_exact_gaussian_components(self) -> ThetaSuperposition:
        r"""Return this superposition with identical Gaussian endpoints summed.

        This is an **algebraic identity, not an approximation**: two components
        whose descriptors are exactly equal denote the same ket, so
        ``c_1 |g> + c_2 |g> = (c_1 + c_2) |g>``.  Nothing is pruned and no
        tolerance is applied, so every observable is invariant under it.  Its
        only effect is to reduce the ``n^2`` pair contractions that a
        characteristic, marginal, or Wigner query must perform.

        The contract is deliberately conservative:

        * only label-free, unpinned pure Gaussians are eligible (see
          :func:`_is_label_free_pure_gaussian`); labelled theta/GKP comb
          descriptors are passed through untouched;
        * grouping uses exact structural equality only
          (:func:`_same_gaussian_descriptor`) -- never ``allclose``, never a
          rounded key, so deliberately near-equal endpoints stay distinct;
        * a group's descriptors may differ only by their scalar exponent ``c``,
          which is absorbed into the coherent coefficient before summing;
        * complex phases, Weyl phases included, ride along in the coefficients
          and are never discarded.

        Coalescing happens strictly *within* one superposition, i.e. within one
        coherent branch.  Different qubit bitstrings, ensemble histories, and
        classical measurement records live in different superpositions and are
        structurally unreachable from here, so no caller can use this method to
        merge across them.
        """

        groups: list[list[int]] = []
        representatives: list[ThetaComponent | None] = []
        for index, component in enumerate(self.components):
            if not _is_label_free_pure_gaussian(component.state):
                # Ineligible: keep as its own untouchable singleton.
                groups.append([index])
                representatives.append(None)
                continue
            for group, representative in zip(groups, representatives):
                if representative is not None and _same_gaussian_descriptor(
                    representative.state, component.state
                ):
                    group.append(index)
                    break
            else:
                groups.append([index])
                representatives.append(component)

        merged: list[ThetaComponent] = []
        for group in groups:
            if len(group) == 1:
                # Identity: never re-exponentiate a component we did not merge.
                merged.append(self.components[group[0]])
                continue
            members = [self.components[index] for index in group]
            # Referencing the largest Re(c) keeps every absorbed factor at
            # modulus <= 1, so the rescaling cannot overflow.
            reference = max(
                members, key=lambda item: complex(item.state.descriptor.c).real
            )
            c_reference = complex(reference.state.descriptor.c)
            values = [
                complex(item.coefficient)
                * complex(np.exp(complex(item.state.descriptor.c) - c_reference))
                for item in members
            ]
            # fsum is correctly rounded and order-independent, so the merge is
            # exact whenever the exponents agree (``exp(0) == 1`` exactly) --
            # which is what makes the Figure 2 ``1:2:1`` amplitudes exact.
            coefficient = complex(
                math.fsum(value.real for value in values),
                math.fsum(value.imag for value in values),
            )
            merged.append(ThetaComponent(coefficient, reference.state))
        # A coefficient that accumulates to exactly zero contributes exactly
        # nothing, so ThetaSuperposition's existing zero filter drops it; that
        # is semantically exact and is not a magnitude threshold.
        return ThetaSuperposition(tuple(merged))

    def transformed(self, transform: Callable[[GKPThetaState], None]) -> ThetaSuperposition:
        components: list[ThetaComponent] = []
        for component in self.components:
            state = component.state.copy()
            transform(state)
            components.append(ThetaComponent(component.coefficient, state))
        return ThetaSuperposition(tuple(components))

    def matrix_element(
        self,
        other: ThetaSuperposition,
        beta_qqpp: Sequence[float] | None = None,
    ) -> complex:
        """Return ``<self|W(beta)|other>`` including every cross term."""

        if self.num_modes != other.num_modes:
            raise ValueError("theta superpositions must have the same mode count.")
        beta = None if beta_qqpp is None else np.asarray(beta_qqpp, dtype=float)
        if beta is not None and beta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected beta shape {(2 * self.num_modes,)}, got {beta.shape}.")
        log_terms: list[complex] = []
        for bra_component in self.components:
            for ket_component in other.components:
                weight = np.conjugate(bra_component.coefficient) * ket_component.coefficient
                if weight == 0.0:
                    continue
                log_terms.append(
                    _log_weight(weight)
                    + _cross_theta_log(bra_component.state, ket_component.state, beta)
                )
        return _stable_sum_from_logs(log_terms)

    def norm_squared(self) -> float:
        value = self.matrix_element(self)
        scale = max(1.0, abs(value.real))
        if abs(value.imag) > 1e-9 * scale:
            raise ArithmeticError(f"theta norm has a non-negligible imaginary residue {value.imag:.3e}.")
        if value.real < -1e-10 * scale:
            raise ArithmeticError(f"theta norm is negative ({value.real:.6e}).")
        return float(max(0.0, value.real))

    def quadrature_marginal(
        self,
        mode: int,
        points: Sequence[float],
        *,
        angle: float = 0.0,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Return the unnormalized coherent branch marginal."""

        measured_mode = int(mode)
        if not 0 <= measured_mode < self.num_modes:
            raise ValueError(f"mode must lie in 0..{self.num_modes - 1}.")
        axis = _validated_marginal_points(points)
        angle_value = float(angle)
        if not math.isfinite(angle_value):
            raise ValueError("homodyne angle must be finite.")

        rotation_matrix = rotation(self.num_modes, measured_mode, angle_value)
        rotated: list[ThetaComponent] = []
        for component in self.components:
            state = component.state.copy()
            if angle_value != 0.0:
                state.apply_symplectic(rotation_matrix)
            rotated.append(ThetaComponent(component.coefficient, state))

        weighted_logs: list[np.ndarray] = []
        theta_time_s = 0.0
        max_intermediate = 1
        implicit_terms = 0
        for bra_component in rotated:
            for ket_component in rotated:
                weight = np.conjugate(bra_component.coefficient) * ket_component.coefficient
                if weight == 0.0:
                    continue
                log_density, pair_stats = cross_gaussian_comb_q_marginal_log(
                    bra_component.state.descriptor,
                    ket_component.state.descriptor,
                    measured_mode,
                    axis,
                    return_stats=True,
                )
                weighted_logs.append(_log_weight(weight) + log_density)
                theta_time_s += float(pair_stats.get("theta_time_s", 0.0))
                max_intermediate = max(
                    max_intermediate,
                    int(pair_stats.get("theta_max_intermediate", 1)),
                )
                implicit_terms += int(pair_stats.get("implicit_terms", 0))
        density = _stable_vector_sum_from_logs(weighted_logs, axis.size)
        stats = {
            "backend": "qomb-native-coherent-cross-marginal",
            "mode": measured_mode,
            "angle": angle_value,
            "axis_points": int(axis.size),
            "component_count": int(len(rotated)),
            "pair_contractions": int(len(weighted_logs)),
            "implicit_terms_across_pairs": int(implicit_terms),
            "theta_max_intermediate": int(max_intermediate),
            "theta_time_s": float(theta_time_s),
        }
        return (density, stats) if return_stats else density


@dataclass(frozen=True)
class SparseThetaLimits:
    """Hard allocation and contraction limits for ``SparseThetaKet``."""

    max_active_branches: int = 256
    max_components_per_branch: int = 512
    max_total_components: int = 8192
    max_pair_contractions: int = 300_000
    max_query_points: int = 16_384
    max_query_work_units: int = 10_000_000
    max_implicit_ket_terms: int | None = None
    max_implicit_doubled_terms: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_active_branches",
            "max_components_per_branch",
            "max_total_components",
            "max_pair_contractions",
            "max_query_points",
            "max_query_work_units",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        for name in ("max_implicit_ket_terms", "max_implicit_doubled_terms"):
            value = getattr(self, name)
            if value is not None and int(value) <= 0:
                raise ValueError(f"{name} must be positive when supplied.")


class SparseThetaResourceError(HybridExecutionError):
    """A hard sparse-state limit rejected an operation before allocation."""

    availability = Availability.RESOURCE_LIMIT

    def __init__(self, operation: str, metric: str, requested: int, limit: int):
        self.operation = str(operation)
        self.metric = str(metric)
        self.requested = int(requested)
        self.limit = int(limit)
        super().__init__(
            f"SparseThetaKet resource limit before {self.operation}: "
            f"{self.metric}={self.requested} exceeds {self.limit}"
        )


@dataclass(frozen=True)
class SparseThetaTelemetry:
    """Exact representation counts recorded after a successful operation."""

    operation: str
    active_bitstrings: tuple[int, ...]
    theta_components: int
    max_components_per_branch: int
    pair_contractions: int
    implicit_ket_terms: int
    implicit_doubled_terms: int
    #: Component counts *before* an exact coalescing step, recorded so the
    #: algebraic reduction stays auditable.  ``None`` for operations that do not
    #: coalesce, which leaves every pre-existing telemetry record unchanged.
    raw_theta_components: int | None = None
    raw_pair_contractions: int | None = None

    def as_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "operation": self.operation,
            "active_bitstrings": self.active_bitstrings,
            "theta_components": self.theta_components,
            "max_components_per_branch": self.max_components_per_branch,
            "pair_contractions": self.pair_contractions,
            "implicit_ket_terms": self.implicit_ket_terms,
            "implicit_doubled_terms": self.implicit_doubled_terms,
        }
        if self.raw_theta_components is not None:
            record["raw_theta_components"] = self.raw_theta_components
            record["coalesced_theta_components"] = self.theta_components
        if self.raw_pair_contractions is not None:
            record["raw_pair_contractions"] = self.raw_pair_contractions
            record["coalesced_pair_contractions"] = self.pair_contractions
        return record


@dataclass(frozen=True)
class OscillatorThetaMixture:
    """Explicit reduced oscillator mixture ``sum_b |psi_b><psi_b|``.

    ``limits`` travels with the mixture so that tracing the qubits out of a
    :class:`SparseThetaKet` does not silently discard its resource policy.  A
    query lowered onto the mixture (a Wigner grid, say) is exactly as expensive
    as one lowered onto the ket, so it must answer to the same limits.
    """

    branches: Mapping[int, ThetaSuperposition]
    limits: SparseThetaLimits | None = None

    def __post_init__(self) -> None:
        copied = {int(bitstring): superposition.copy() for bitstring, superposition in self.branches.items()}
        if not copied:
            raise ValueError("oscillator mixture needs at least one branch.")
        modes = next(iter(copied.values())).num_modes
        if any(superposition.num_modes != modes for superposition in copied.values()):
            raise ValueError("all oscillator-mixture branches must have the same mode count.")
        object.__setattr__(self, "branches", copied)
        object.__setattr__(self, "limits", self.limits or SparseThetaLimits())

    @property
    def num_modes(self) -> int:
        return next(iter(self.branches.values())).num_modes

    @property
    def theta_components(self) -> int:
        """Total coherent components across every branch."""

        return int(sum(len(superposition.components) for superposition in self.branches.values()))

    @property
    def pair_contractions(self) -> int:
        """``P = sum_b n_b^2``: cross-component contractions per query point."""

        return int(
            sum(len(superposition.components) ** 2 for superposition in self.branches.values())
        )

    def coalesce_exact_gaussian_components(self) -> OscillatorThetaMixture:
        """Return the mixture with each branch's identical Gaussians summed.

        Coalescing is applied **per branch**.  Branches of a mixture are
        incoherent by construction -- they are exactly the traced-out qubit
        bitstrings and reset histories -- so an incoherent mixture can never be
        converted into a coherent superposition by this method, no matter how
        alike two branches' components look.
        """

        return OscillatorThetaMixture(
            {
                bitstring: superposition.coalesce_exact_gaussian_components()
                for bitstring, superposition in self.branches.items()
            },
            self.limits,
        )

    def preflight_query(self, operation: str, *, points: int, work_units: int) -> None:
        """Reject an over-budget query *before* any contraction is performed."""

        limits = self.limits or SparseThetaLimits()
        point_count = int(points)
        requested_work = int(work_units)
        if point_count > limits.max_query_points:
            raise SparseThetaResourceError(
                operation, "query_points", point_count, limits.max_query_points
            )
        if requested_work > limits.max_query_work_units:
            raise SparseThetaResourceError(
                operation, "query_work_units", requested_work, limits.max_query_work_units
            )

    def norm(self) -> float:
        return float(sum(superposition.norm_squared() for superposition in self.branches.values()))

    def characteristic_many(
        self,
        betas_qqpp: Sequence[Sequence[float]],
        *,
        normalize: bool = True,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        betas = np.asarray(betas_qqpp, dtype=float)
        if betas.ndim != 2 or betas.shape[1:] != (2 * self.num_modes,):
            raise ValueError(
                f"expected beta array shape (K, {2 * self.num_modes}), got {betas.shape}."
            )
        values = np.asarray(
            [
                sum(
                    (
                        superposition.matrix_element(superposition, beta)
                        for superposition in self.branches.values()
                    ),
                    0.0 + 0.0j,
                )
                for beta in betas
            ],
            dtype=complex,
        )
        norm = None
        normalization_source = "none"
        separate_norm_contraction = False
        if normalize:
            zero_rows = np.flatnonzero(np.all(betas == 0.0, axis=1))
            if zero_rows.size:
                norm_value = complex(values[int(zero_rows[0])])
                scale = max(1.0, abs(norm_value.real))
                if abs(norm_value.imag) > 1e-9 * scale or norm_value.real <= 0.0:
                    raise ArithmeticError(
                        f"invalid zero-harmonic norm {norm_value!r} in characteristic batch."
                    )
                norm = float(norm_value.real)
                normalization_source = "zero_harmonic"
            else:
                norm = self.norm()
                normalization_source = "separate_norm"
                separate_norm_contraction = True
            if norm <= 0.0:
                raise ZeroDivisionError("cannot normalize a zero-norm oscillator mixture.")
            values /= norm
        pair_contractions = sum(
            len(superposition.components) ** 2 for superposition in self.branches.values()
        )
        stats = {
            "backend": "qomb-native-coherent-characteristic-batch",
            "beta_count": int(betas.shape[0]),
            "pair_contractions_per_beta": int(pair_contractions),
            "pair_contractions": int(
                pair_contractions
                * (betas.shape[0] + int(separate_norm_contraction))
            ),
            "normalization": None if norm is None else float(norm),
            "normalization_source": normalization_source,
        }
        return (values, stats) if return_stats else values

    def characteristic(self, beta_qqpp: Sequence[float], *, normalize: bool = True) -> complex:
        values = self.characteristic_many((beta_qqpp,), normalize=normalize)
        return complex(values[0])

    def quadrature_marginal(
        self,
        mode: int,
        points: Sequence[float],
        *,
        angle: float = 0.0,
        normalize: bool = True,
        return_stats: bool = False,
        physicality_rtol: float = 1e-10,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        axis = _validated_marginal_points(points)
        branch_values: list[np.ndarray] = []
        branch_stats: list[dict[str, Any]] = []
        for superposition in self.branches.values():
            values, stats = superposition.quadrature_marginal(
                mode,
                axis,
                angle=angle,
                return_stats=True,
            )
            branch_values.append(values)
            branch_stats.append(stats)
        complex_density = np.sum(branch_values, axis=0)
        norm = None
        if normalize:
            norm = self.norm()
            if norm <= 0.0:
                raise ZeroDivisionError("cannot normalize a zero-norm oscillator mixture.")
            complex_density /= norm

        scale = max(1.0, float(np.max(np.abs(complex_density.real))))
        tolerance = float(physicality_rtol) * scale
        max_imaginary = float(np.max(np.abs(complex_density.imag)))
        if max_imaginary > tolerance:
            raise FloatingPointError(
                "coherent homodyne density has non-negligible imaginary residue: "
                f"{max_imaginary:.3e} > {tolerance:.3e}"
            )
        density = np.asarray(complex_density.real, dtype=float)
        minimum_before = float(np.min(density))
        if minimum_before < -tolerance:
            raise FloatingPointError(
                "coherent homodyne density is negative beyond tolerance: "
                f"{minimum_before:.3e} < {-tolerance:.3e}"
            )
        tiny_negative = np.minimum(density, 0.0)
        trap = getattr(np, "trapezoid", None) or np.trapz
        corrected_negative_mass = float(-trap(tiny_negative, axis))
        density = np.maximum(density, 0.0)
        covered_mass = float(trap(density, axis))
        stats = {
            "backend": "qomb-native-coherent-homodyne",
            "mode": int(mode),
            "angle": float(angle),
            "axis_points": int(axis.size),
            "branch_count": int(len(self.branches)),
            "pair_contractions": int(
                sum(item["pair_contractions"] for item in branch_stats)
            ),
            "implicit_terms_across_pairs": int(
                sum(item["implicit_terms_across_pairs"] for item in branch_stats)
            ),
            "theta_max_intermediate": int(
                max((item["theta_max_intermediate"] for item in branch_stats), default=1)
            ),
            "theta_time_s": float(sum(item["theta_time_s"] for item in branch_stats)),
            "normalization": None if norm is None else float(norm),
            "normalization_source": "exact_joint_norm" if normalize else "none",
            "covered_mass": covered_mass,
            "max_imaginary_residue": max_imaginary,
            "minimum_density_before_roundoff_correction": minimum_before,
            "roundoff_negative_mass_corrected": corrected_negative_mass,
            "physicality_tolerance": tolerance,
        }
        return (density, stats) if return_stats else density


@dataclass(init=False)
class SparseThetaKet:
    """Sparse computational qubits tensor coherent pure-theta components."""

    num_qubits: int
    modes: tuple[Wire, ...]
    branches: dict[int, ThetaSuperposition]
    limits: SparseThetaLimits
    telemetry: list[SparseThetaTelemetry]
    _qubit_wires: tuple[Wire, ...] | None = field(default=None, repr=False)

    def __init__(
        self,
        num_qubits: int,
        modes: Sequence[Wire],
        branches: Mapping[int, ThetaSuperposition],
        limits: SparseThetaLimits | None = None,
        telemetry: Sequence[SparseThetaTelemetry] | None = None,
        *,
        qubit_wires: Sequence[Wire] | None = None,
    ) -> None:
        self.num_qubits = int(num_qubits)
        if self.num_qubits < 0:
            raise ValueError("num_qubits must be nonnegative.")
        self.modes = tuple(modes)
        if any(wire.kind is not WireKind.MODE for wire in self.modes):
            raise ValueError("SparseThetaKet modes must all be mode wires.")
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("SparseThetaKet modes must be distinct.")
        if qubit_wires is None:
            self._qubit_wires = None
        else:
            wires = tuple(qubit_wires)
            if len(wires) != self.num_qubits or any(wire.kind is not WireKind.QUBIT for wire in wires):
                raise ValueError("qubit_wires must contain num_qubits distinct qubit wires.")
            if len(set(wires)) != len(wires):
                raise ValueError("qubit_wires must be distinct.")
            self._qubit_wires = wires
        self.branches = {int(bitstring): superposition.copy() for bitstring, superposition in branches.items()}
        if not self.branches:
            raise ValueError("SparseThetaKet needs at least one active bitstring.")
        dimension = 1 << self.num_qubits
        if any(bitstring < 0 or bitstring >= dimension for bitstring in self.branches):
            raise ValueError(f"branch bitstrings must lie in 0..{dimension - 1}.")
        if any(superposition.num_modes != len(self.modes) for superposition in self.branches.values()):
            raise ValueError("every theta branch must match the declared mode count.")
        self.limits = limits or SparseThetaLimits()
        self.telemetry = list(telemetry or ())
        self._preflight_actual("initialize", self.branches)
        if not self.telemetry:
            self._record("initialize")

    @classmethod
    def vacuum(
        cls,
        num_qubits: int,
        modes: Sequence[Wire],
        *,
        limits: SparseThetaLimits | None = None,
        qubit_wires: Sequence[Wire] | None = None,
    ) -> SparseThetaKet:
        modes_tuple = tuple(modes)
        component = ThetaComponent(1.0 + 0.0j, GKPThetaState.vacuum(len(modes_tuple)))
        return cls(
            num_qubits,
            modes_tuple,
            {0: ThetaSuperposition((component,))},
            limits,
            qubit_wires=qubit_wires,
        )

    @classmethod
    def from_theta_state(
        cls,
        theta_state: GKPThetaState,
        *,
        num_qubits: int,
        modes: Sequence[Wire],
        qubit_wires: Sequence[Wire] | None = None,
        bitstring: int = 0,
        limits: SparseThetaLimits | None = None,
        normalize: bool = True,
    ) -> SparseThetaKet:
        """Return ``|bitstring> tensor |theta_state>`` as a sparse joint ket.

        This is the typed injection path for an existing finite-energy state
        (for example a logical GKP mode) into a hybrid program.  The input is
        copied transactionally: ``theta_state`` is never mutated or aliased, so
        a failed validation leaves the caller's state untouched.

        ``modes`` declares the wire order of ``theta_state``'s modes; it is
        load-bearing and validated against the descriptor's mode count.

        ``normalize=True`` (the default) rescales the coherent coefficient so
        the injected ket has unit norm.  This matters: pure-comb descriptors
        such as :meth:`~qomb.state.GKPThetaState.qunaught` carry an
        arbitrary overall scale and are **not** normalized, so injecting one
        verbatim would make branch weights fail to sum to one.  Pass
        ``normalize=False`` to preserve the descriptor's own scale.
        """

        if not isinstance(theta_state, GKPThetaState):
            raise TypeError(
                f"from_theta_state needs a GKPThetaState, got {type(theta_state).__name__}."
            )
        modes_tuple = tuple(modes)
        if theta_state.num_modes != len(modes_tuple):
            raise ValueError(
                f"theta state has {theta_state.num_modes} modes but {len(modes_tuple)} "
                "mode wires were declared."
            )
        qubit_count = int(num_qubits)
        if qubit_count < 0:
            raise ValueError("num_qubits must be nonnegative.")
        index = int(bitstring)
        if not 0 <= index < (1 << qubit_count):
            raise ValueError(f"bitstring must lie in 0..{(1 << qubit_count) - 1}.")
        # ThetaComponent copies the descriptor, so the caller keeps ownership.
        component = ThetaComponent(1.0 + 0.0j, theta_state)
        superposition = ThetaSuperposition((component,))
        if normalize:
            norm_squared = superposition.norm_squared()
            if norm_squared <= 0.0:
                raise ZeroDivisionError("cannot normalize a zero-norm theta state.")
            superposition = ThetaSuperposition(
                (ThetaComponent(1.0 / math.sqrt(norm_squared), theta_state),)
            )
        return cls(
            qubit_count,
            modes_tuple,
            {index: superposition},
            limits,
            qubit_wires=qubit_wires,
        )

    def copy(self) -> SparseThetaKet:
        """Return an independent deep copy of this joint ket."""

        return SparseThetaKet(
            self.num_qubits,
            self.modes,
            self.branches,
            self.limits,
            qubit_wires=self._qubit_wires,
        )

    @property
    def num_modes(self) -> int:
        return len(self.modes)

    @property
    def qubit_wires(self) -> tuple[Wire, ...] | None:
        return self._qubit_wires

    @staticmethod
    def _counts(branches: Mapping[int, ThetaSuperposition]) -> dict[str, int]:
        component_counts = [len(superposition.components) for superposition in branches.values()]
        return {
            "active_branches": len(branches),
            "max_components_per_branch": max(component_counts, default=0),
            "total_components": sum(component_counts),
            "pair_contractions": sum(count * count for count in component_counts),
            "implicit_ket_terms": sum(superposition.implicit_ket_terms for superposition in branches.values()),
            "implicit_doubled_terms": sum(
                superposition.implicit_doubled_terms for superposition in branches.values()
            ),
        }

    def _preflight_counts(self, operation: str, counts: Mapping[str, int]) -> None:
        checks = (
            ("active_branches", self.limits.max_active_branches),
            ("max_components_per_branch", self.limits.max_components_per_branch),
            ("total_components", self.limits.max_total_components),
            ("pair_contractions", self.limits.max_pair_contractions),
            ("implicit_ket_terms", self.limits.max_implicit_ket_terms),
            ("implicit_doubled_terms", self.limits.max_implicit_doubled_terms),
        )
        for metric, limit in checks:
            if limit is not None and int(counts[metric]) > int(limit):
                raise SparseThetaResourceError(operation, metric, int(counts[metric]), int(limit))

    def _preflight_actual(self, operation: str, branches: Mapping[int, ThetaSuperposition]) -> None:
        self._preflight_counts(operation, self._counts(branches))

    def preflight_query(self, operation: str, *, points: int, work_units: int) -> None:
        point_count = int(points)
        requested_work = int(work_units)
        if point_count > self.limits.max_query_points:
            raise SparseThetaResourceError(
                operation,
                "query_points",
                point_count,
                self.limits.max_query_points,
            )
        if requested_work > self.limits.max_query_work_units:
            raise SparseThetaResourceError(
                operation,
                "query_work_units",
                requested_work,
                self.limits.max_query_work_units,
            )

    def _record(self, operation: str) -> None:
        counts = self._counts(self.branches)
        self.telemetry.append(
            SparseThetaTelemetry(
                operation=str(operation),
                active_bitstrings=tuple(sorted(self.branches)),
                theta_components=counts["total_components"],
                max_components_per_branch=counts["max_components_per_branch"],
                pair_contractions=counts["pair_contractions"],
                implicit_ket_terms=counts["implicit_ket_terms"],
                implicit_doubled_terms=counts["implicit_doubled_terms"],
            )
        )

    def _commit(self, operation: str, branches: Mapping[int, ThetaSuperposition]) -> SparseThetaKet:
        self.branches = dict(branches)
        self._record(operation)
        return self

    def _positions(self, wires: Sequence[Wire]) -> tuple[int, ...]:
        targets = tuple(wires)
        if self._qubit_wires is None:
            if len(targets) != self.num_qubits or len(set(targets)) != self.num_qubits:
                raise ValueError(
                    "qubit wire order is unknown; supply qubit_wires at construction or first apply a full-register unitary."
                )
            self._qubit_wires = targets
        positions = {wire: index for index, wire in enumerate(self._qubit_wires)}
        try:
            return tuple(positions[wire] for wire in targets)
        except KeyError as exc:
            raise ValueError(f"operation references undeclared qubit wire {exc.args[0]!r}.") from exc

    def _mode_indices(self, targets: Sequence[Wire]) -> tuple[int, ...]:
        positions = {wire: index for index, wire in enumerate(self.modes)}
        try:
            return tuple(positions[wire] for wire in targets)
        except KeyError as exc:
            raise ValueError(f"operation references undeclared mode wire {exc.args[0]!r}.") from exc

    def _global_affine(self, op: AffineGaussian) -> tuple[np.ndarray, np.ndarray]:
        target_modes = self._mode_indices(op.targets)
        # Both global data and AffineGaussian's local block use qqpp order.
        # Keep target order load-bearing: (q_targets..., p_targets...).
        indices = list(target_modes) + [self.num_modes + index for index in target_modes]
        matrix = np.eye(2 * self.num_modes)
        displacement = np.zeros(2 * self.num_modes)
        matrix[np.ix_(indices, indices)] = op.matrix
        displacement[indices] = op.displacement
        return matrix, displacement

    @staticmethod
    def _local_basis(bitstring: int, positions: Sequence[int], num_qubits: int) -> int:
        local = 0
        for position in positions:
            shift = num_qubits - 1 - int(position)
            local = (local << 1) | ((int(bitstring) >> shift) & 1)
        return local

    @staticmethod
    def _replace_local_basis(
        bitstring: int,
        positions: Sequence[int],
        local: int,
        num_qubits: int,
    ) -> int:
        out = int(bitstring)
        target_count = len(tuple(positions))
        for local_position, position in enumerate(positions):
            shift = num_qubits - 1 - int(position)
            bit = (int(local) >> (target_count - 1 - local_position)) & 1
            out = (out | (1 << shift)) if bit else (out & ~(1 << shift))
        return out

    def apply_qubit_unitary(self, op: QubitUnitary) -> SparseThetaKet:
        positions = self._positions(op.targets)
        projected_counts: dict[int, int] = {}
        projected_ket_terms = 0
        projected_doubled_terms = 0
        source_term_counts = {
            bitstring: (superposition.implicit_ket_terms, superposition.implicit_doubled_terms)
            for bitstring, superposition in self.branches.items()
        }
        for bitstring, superposition in self.branches.items():
            in_local = self._local_basis(bitstring, positions, self.num_qubits)
            for out_local, amplitude in enumerate(op.matrix[:, in_local]):
                if amplitude == 0.0:
                    continue
                destination = self._replace_local_basis(bitstring, positions, out_local, self.num_qubits)
                projected_counts[destination] = projected_counts.get(destination, 0) + len(superposition.components)
                projected_ket_terms += source_term_counts[bitstring][0]
                projected_doubled_terms += source_term_counts[bitstring][1]
        counts = {
            "active_branches": len(projected_counts),
            "max_components_per_branch": max(projected_counts.values(), default=0),
            "total_components": sum(projected_counts.values()),
            "pair_contractions": sum(count * count for count in projected_counts.values()),
            "implicit_ket_terms": projected_ket_terms,
            "implicit_doubled_terms": projected_doubled_terms,
        }
        operation = f"qubit_unitary:{op.source.name}"
        self._preflight_counts(operation, counts)

        components_by_branch: dict[int, list[ThetaComponent]] = {}
        for bitstring, superposition in self.branches.items():
            in_local = self._local_basis(bitstring, positions, self.num_qubits)
            for out_local, amplitude in enumerate(op.matrix[:, in_local]):
                if amplitude == 0.0:
                    continue
                destination = self._replace_local_basis(bitstring, positions, out_local, self.num_qubits)
                destination_components = components_by_branch.setdefault(destination, [])
                destination_components.extend(
                    ThetaComponent(amplitude * component.coefficient, component.state)
                    for component in superposition.components
                    if amplitude * component.coefficient != 0.0
                )
        branches = {
            bitstring: ThetaSuperposition(tuple(components))
            for bitstring, components in components_by_branch.items()
        }
        return self._commit(operation, branches)

    def apply_affine_gaussian(self, op: AffineGaussian) -> SparseThetaKet:
        matrix, displacement = self._global_affine(op)
        operation = f"affine_gaussian:{op.source.name}"

        def transform(state: GKPThetaState) -> None:
            state.apply_symplectic(matrix)
            state.displace(displacement)

        branches = {
            bitstring: superposition.transformed(transform)
            for bitstring, superposition in self.branches.items()
        }
        self._preflight_actual(operation, branches)
        return self._commit(operation, branches)

    def apply_z_controlled_gaussian(self, op: ZControlledGaussian) -> SparseThetaKet:
        positions = self._positions(op.controls)
        plus_matrix, plus_displacement = self._global_affine(op.plus)
        minus_matrix, minus_displacement = self._global_affine(op.minus)
        operation = f"z_controlled_gaussian:{op.source.name}"
        branches: dict[int, ThetaSuperposition] = {}
        for bitstring, superposition in self.branches.items():
            local = self._local_basis(bitstring, positions, self.num_qubits)
            parity = int(local).bit_count() & 1
            matrix, displacement = (
                (plus_matrix, plus_displacement) if parity == 0 else (minus_matrix, minus_displacement)
            )

            def transform(state: GKPThetaState, matrix=matrix, displacement=displacement) -> None:
                state.apply_symplectic(matrix)
                state.displace(displacement)

            branches[bitstring] = superposition.transformed(transform)
        self._preflight_actual(operation, branches)
        return self._commit(operation, branches)

    def coalesce_exact_gaussian_components(self) -> SparseThetaKet:
        """Sum exactly identical Gaussian endpoints inside every qubit branch.

        Opt-in and exact: see
        :meth:`ThetaSuperposition.coalesce_exact_gaussian_components` for the
        contract.  Coalescing runs independently within each bitstring's own
        superposition, so components belonging to different bitstrings are never
        merged.  Mutates and returns ``self``, matching the other operations on
        this class; call :meth:`copy` first to keep the raw state.

        The recorded telemetry keeps both the raw and the coalesced counts.
        """

        branches = {
            bitstring: superposition.coalesce_exact_gaussian_components()
            for bitstring, superposition in self.branches.items()
        }
        raw = self._counts(self.branches)
        self.branches = branches
        counts = self._counts(self.branches)
        self.telemetry.append(
            SparseThetaTelemetry(
                operation="coalesce_exact_gaussian_components",
                active_bitstrings=tuple(sorted(self.branches)),
                theta_components=counts["total_components"],
                max_components_per_branch=counts["max_components_per_branch"],
                pair_contractions=counts["pair_contractions"],
                implicit_ket_terms=counts["implicit_ket_terms"],
                implicit_doubled_terms=counts["implicit_doubled_terms"],
                raw_theta_components=raw["total_components"],
                raw_pair_contractions=raw["pair_contractions"],
            )
        )
        return self

    def trace_qubits(self) -> OscillatorThetaMixture:
        """Trace computational qubits without dropping same-branch cross terms.

        The ket's ``limits`` travel with the mixture: a query lowered onto the
        traced state must answer to the same resource policy as one lowered onto
        the ket.
        """

        return OscillatorThetaMixture(self.branches, self.limits)

    def norm(self) -> float:
        return self.trace_qubits().norm()

    def characteristic(self, beta_qqpp: Sequence[float], *, normalize: bool = True) -> complex:
        values = self.characteristic_many((beta_qqpp,), normalize=normalize)
        return complex(values[0])

    def characteristic_many(
        self,
        betas_qqpp: Sequence[Sequence[float]],
        *,
        normalize: bool = True,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        betas = np.asarray(betas_qqpp, dtype=float)
        if betas.ndim != 2 or betas.shape[1:] != (2 * self.num_modes,):
            raise ValueError(
                f"expected beta array shape (K, {2 * self.num_modes}), got {betas.shape}."
            )
        pair_contractions = self._counts(self.branches)["pair_contractions"]
        needs_separate_norm = bool(normalize) and not bool(
            np.any(np.all(betas == 0.0, axis=1))
        )
        self.preflight_query(
            "characteristic_many",
            points=int(betas.shape[0]),
            work_units=int(
                pair_contractions * (betas.shape[0] + int(needs_separate_norm))
            ),
        )
        return self.trace_qubits().characteristic_many(
            betas,
            normalize=normalize,
            return_stats=return_stats,
        )

    def quadrature_marginal(
        self,
        mode: int,
        points: Sequence[float],
        *,
        angle: float = 0.0,
        normalize: bool = True,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        axis = _validated_marginal_points(points)
        pair_contractions = self._counts(self.branches)["pair_contractions"]
        self.preflight_query(
            "homodyne_density",
            points=int(axis.size),
            work_units=int(pair_contractions * axis.size),
        )
        return self.trace_qubits().quadrature_marginal(
            mode,
            axis,
            angle=angle,
            normalize=normalize,
            return_stats=return_stats,
        )

    def qubit_probabilities(self, targets: Sequence[Wire] | None = None) -> np.ndarray:
        if targets is None:
            if self._qubit_wires is None:
                raise ValueError("qubit wire order is unknown.")
            targets = self._qubit_wires
        positions = self._positions(targets)
        probabilities = np.zeros(1 << len(positions), dtype=float)
        for bitstring, superposition in self.branches.items():
            local = self._local_basis(bitstring, positions, self.num_qubits)
            probabilities[local] += superposition.norm_squared()
        total = float(np.sum(probabilities))
        if total <= 0.0:
            raise ZeroDivisionError("cannot normalize zero qubit probabilities.")
        return probabilities / total
