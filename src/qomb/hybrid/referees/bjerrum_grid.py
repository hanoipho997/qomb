"""Independent position-grid referee for Bjerrum--Andersen--Rabl (2025).

This module implements Eqs. (21) and (24) of arXiv:2410.22385v3 directly in
the paper convention ``[q,p]=i``.  It deliberately does not construct or
contract theta descriptors.  The only theta-specific routines below are
separate comparison helpers that sample an already-created
``SparseThetaKet`` on the same physical grid.

For ``M=2**N`` and ``l in {-(M-1)/2, ..., (M-1)/2}``, Eq. (21) gives

``phi_l(q) = psi_W(q-l*P_q/M) * v(M*q/P_q)``.

Tracing out the qubits gives Eq. (24),
``rho = sum_l |phi_l><phi_l|``.  Cross terms within each ``phi_l`` are never
discarded, while different ``l`` branches add incoherently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from ..papers.bjerrum2025 import (
    Bjerrum2025Parameters,
    periodic_interpolant,
    qudit_x_eigenvalues,
    uv_matrix,
)

_TRAP = getattr(np, "trapezoid", None) or np.trapz


def _finite_increasing_axis(values: Sequence[float], *, name: str) -> np.ndarray:
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or axis.size < 2 or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must contain at least two finite values.")
    if np.any(np.diff(axis) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    return axis


def _normalized_gaussian(q: np.ndarray, width: float) -> np.ndarray:
    normalization = (math.pi * float(width) ** 2) ** -0.25
    return normalization * np.exp(-0.5 * (np.asarray(q, dtype=float) / float(width)) ** 2)


def _stable_component_sum(log_terms: np.ndarray) -> np.ndarray:
    """Sum component log amplitudes along axis zero without overflow."""

    logs = np.asarray(log_terms, dtype=complex)
    shifts = np.max(logs.real, axis=0)
    scaled = np.sum(np.exp(logs - shifts[None, :]), axis=0)
    out = np.zeros(logs.shape[1], dtype=complex)
    nonzero = scaled != 0.0
    out[nonzero] = np.exp(shifts[nonzero]) * scaled[nonzero]
    return out


@dataclass(frozen=True)
class WignerGrid:
    """Paper-convention Wigner function with ``integral dq dp W = 1``."""

    q: np.ndarray
    p: np.ndarray
    values: np.ndarray
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        q = _finite_increasing_axis(self.q, name="q")
        p = _finite_increasing_axis(self.p, name="p")
        values = np.asarray(self.values, dtype=float)
        if values.shape != (q.size, p.size) or not np.all(np.isfinite(values)):
            raise ValueError("Wigner values must be finite with shape (len(q), len(p)).")
        object.__setattr__(self, "q", q.copy())
        object.__setattr__(self, "p", p.copy())
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))

    @property
    def covered_mass(self) -> float:
        return float(_TRAP(_TRAP(self.values, self.p, axis=1), self.q))


@dataclass(frozen=True)
class GKPFitResult:
    delta: float
    kappa: float
    fidelity: float
    success: bool
    evaluations: int
    target_delta: float
    target_kappa: float
    fixed_kappa_delta: float
    fixed_kappa_fidelity: float
    fixed_kappa_fidelity_loss: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "delta": float(self.delta),
            "kappa": float(self.kappa),
            "fidelity": float(self.fidelity),
            "success": bool(self.success),
            "evaluations": int(self.evaluations),
            "target_delta": float(self.target_delta),
            "target_kappa": float(self.target_kappa),
            "fixed_kappa_delta": float(self.fixed_kappa_delta),
            "fixed_kappa_fidelity": float(self.fixed_kappa_fidelity),
            "fixed_kappa_fidelity_loss": float(self.fixed_kappa_fidelity_loss),
            "fixed_kappa_delta_relative_error": float(
                abs(self.fixed_kappa_delta / self.target_delta - 1.0)
            ),
            "relative_delta_error": float(abs(self.delta / self.target_delta - 1.0)),
            "relative_kappa_error": float(abs(self.kappa / self.target_kappa - 1.0)),
        }


@dataclass(frozen=True)
class GridThetaComparison:
    num_qubits: int
    grid_norm: float
    theta_norm: float
    reduced_kernel_relative_l2: float
    reduced_kernel_max_abs: float
    homodyne_max_abs: float
    homodyne_l1: float
    grid_purity: float
    theta_grid_purity: float
    characteristic_betas: tuple[tuple[float, float], ...]
    grid_characteristic: tuple[complex, ...]
    theta_characteristic: tuple[complex, ...]

    @property
    def purity_abs_error(self) -> float:
        return float(abs(self.grid_purity - self.theta_grid_purity))

    @property
    def characteristic_max_abs(self) -> float:
        return float(
            max(
                (
                    abs(grid_value - theta_value)
                    for grid_value, theta_value in zip(
                        self.grid_characteristic, self.theta_characteristic
                    )
                ),
                default=0.0,
            )
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": int(self.num_qubits),
            "grid_norm": float(self.grid_norm),
            "theta_norm": float(self.theta_norm),
            "norm_abs_error": float(abs(self.grid_norm - self.theta_norm)),
            "reduced_kernel_relative_l2": float(self.reduced_kernel_relative_l2),
            "reduced_kernel_max_abs": float(self.reduced_kernel_max_abs),
            "homodyne_max_abs": float(self.homodyne_max_abs),
            "homodyne_l1": float(self.homodyne_l1),
            "grid_purity": float(self.grid_purity),
            "theta_grid_purity": float(self.theta_grid_purity),
            "purity_abs_error": self.purity_abs_error,
            "characteristic_max_abs": self.characteristic_max_abs,
            "characteristic": [
                {
                    "beta_q": float(beta[0]),
                    "beta_p": float(beta[1]),
                    "grid_real": float(grid_value.real),
                    "grid_imag": float(grid_value.imag),
                    "theta_real": float(theta_value.real),
                    "theta_imag": float(theta_value.imag),
                    "abs_error": float(abs(grid_value - theta_value)),
                }
                for beta, grid_value, theta_value in zip(
                    self.characteristic_betas,
                    self.grid_characteristic,
                    self.theta_characteristic,
                )
            ],
        }


class BjerrumGridState:
    """Eq. (21)/(24) state evaluated by ordinary one-dimensional quadrature."""

    def __init__(
        self,
        parameters: Bjerrum2025Parameters,
        q: Sequence[float],
    ) -> None:
        self.parameters = parameters
        self.q = _finite_increasing_axis(q, name="q").copy()
        spacing = np.diff(self.q)
        if not np.allclose(spacing, spacing[0], rtol=1e-12, atol=1e-14):
            raise ValueError("the Bjerrum grid must be uniformly spaced.")
        self.dq = float(spacing[0])
        self.samples = np.asarray(uv_matrix(parameters)[:, 0], dtype=complex)
        self.labels = qudit_x_eigenvalues(parameters.num_qubits)
        self.branches = self.branch_wavefunctions(self.q)
        self.raw_norm = float(
            _TRAP(np.sum(np.abs(self.branches) ** 2, axis=0), self.q)
        )
        if not math.isfinite(self.raw_norm) or self.raw_norm <= 0.0:
            raise FloatingPointError("Eq. (24) grid has a nonpositive or nonfinite norm.")

    @classmethod
    def from_box(
        cls,
        parameters: Bjerrum2025Parameters,
        *,
        half_width: float,
        points: int,
    ) -> BjerrumGridState:
        half = float(half_width)
        count = int(points)
        if not math.isfinite(half) or half <= 0.0:
            raise ValueError("half_width must be positive and finite.")
        if count < 65:
            raise ValueError("points must be at least 65.")
        return cls(parameters, np.linspace(-half, half, count, dtype=float))

    @property
    def dimension(self) -> int:
        return self.parameters.dimension

    def branch_wavefunctions(self, q: Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate all exact Eq. (21) branch wavefunctions at paper ``q``."""

        axis = np.asarray(q, dtype=float)
        flat = axis.reshape(-1)
        interpolation = periodic_interpolant(
            self.samples,
            self.dimension * flat / self.parameters.peak_spacing,
        )
        shifts = self.labels * self.parameters.peak_spacing / self.dimension
        envelopes = _normalized_gaussian(
            flat[None, :] - shifts[:, None],
            self.parameters.envelope_width,
        )
        return (envelopes * interpolation[None, :]).reshape(
            (self.dimension,) + axis.shape
        )

    def reduced_density_kernel(
        self,
        q: Sequence[float],
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """Return ``rho(q_i,q_j)`` from Eq. (24) on a requested paper grid."""

        axis = _finite_increasing_axis(q, name="q")
        branches = self.branch_wavefunctions(axis)
        kernel = branches.T @ branches.conjugate()
        return kernel / self.raw_norm if normalize else kernel

    def q_density(
        self,
        points: Sequence[float] | None = None,
        *,
        canonical: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Return the pointwise homodyne density in paper or canonical ``q``.

        Both coordinate systems now use the same physical ``[q,p]=i`` units.
        The ``canonical`` flag is retained solely for call compatibility with
        archived comparison scripts.
        """

        if points is None:
            axis = self.q
        else:
            axis = _finite_increasing_axis(points, name="homodyne points")
        values = np.sum(np.abs(self.branch_wavefunctions(axis)) ** 2, axis=0)
        if normalize:
            values = values / self.raw_norm
        return np.asarray(values, dtype=float)

    def characteristic(
        self,
        beta_qqpp: Sequence[float],
        *,
        normalize: bool = True,
    ) -> complex:
        """Return the canonical ``hbar=1``/``qqpp`` Weyl characteristic by grid quadrature."""

        beta = np.asarray(beta_qqpp, dtype=float)
        if beta.shape != (2,) or not np.all(np.isfinite(beta)):
            raise ValueError("beta_qqpp must contain two finite canonical values.")
        delta_q = float(beta[1])
        shifted = self.branch_wavefunctions(self.q + delta_q)
        phase = np.exp(1.0j * float(beta[0]) * (self.q + 0.5 * delta_q))
        integrand = np.sum(self.branches.conjugate() * shifted, axis=0) * phase
        value = complex(_TRAP(integrand, self.q))
        return value / self.raw_norm if normalize else value

    def branch_gram(self, *, normalize: bool = True) -> np.ndarray:
        gram = np.empty((self.dimension, self.dimension), dtype=complex)
        for left in range(self.dimension):
            for right in range(self.dimension):
                gram[left, right] = _TRAP(
                    self.branches[left].conjugate() * self.branches[right],
                    self.q,
                )
        return gram / self.raw_norm if normalize else gram

    def purity(self) -> float:
        gram = self.branch_gram(normalize=True)
        value = float(np.sum(np.abs(gram) ** 2).real)
        return value

    def wigner(
        self,
        q: Sequence[float],
        p: Sequence[float],
        *,
        y_half_width: float,
        y_points: int,
        imaginary_tolerance: float = 2e-9,
    ) -> WignerGrid:
        r"""Evaluate ``W(q,p)=pi^-1 int dy e^(2ipy) rho(q-y,q+y)``.

        The calculation uses Eq. (24) wavefunctions directly.  ``q`` and ``p``
        are in the paper's ``[q,p]=i`` convention.
        """

        q_axis = _finite_increasing_axis(q, name="Wigner q")
        p_axis = _finite_increasing_axis(p, name="Wigner p")
        y_half = float(y_half_width)
        count = int(y_points)
        if not math.isfinite(y_half) or y_half <= 0.0:
            raise ValueError("y_half_width must be positive and finite.")
        if count < 65 or count % 2 == 0:
            raise ValueError("y_points must be an odd integer of at least 65.")
        y = np.linspace(-y_half, y_half, count, dtype=float)
        weights = np.full(count, 1.0, dtype=float)
        weights[[0, -1]] = 0.5
        dy = float(y[1] - y[0])
        transform = np.exp(2.0j * np.outer(p_axis, y)) * (weights * dy)[None, :]
        values = np.empty((q_axis.size, p_axis.size), dtype=float)
        max_imaginary = 0.0
        for index, center in enumerate(q_axis):
            left = self.branch_wavefunctions(center - y)
            right = self.branch_wavefunctions(center + y)
            rho_line = np.sum(left * right.conjugate(), axis=0) / self.raw_norm
            row = (transform @ rho_line) / math.pi
            max_imaginary = max(max_imaginary, float(np.max(np.abs(row.imag))))
            values[index] = row.real
        scale = max(1.0, float(np.max(np.abs(values))))
        if max_imaginary > float(imaginary_tolerance) * scale:
            raise FloatingPointError(
                "Wigner transform has a non-negligible imaginary residue: "
                f"{max_imaginary:.3e}."
            )
        diagnostics = {
            "source_equation": "arXiv:2410.22385v3 Eq. (24)",
            "convention": "paper [q,p]=i",
            "state_grid_points": int(self.q.size),
            "state_half_width": float(max(abs(self.q[0]), abs(self.q[-1]))),
            "state_spacing": float(self.dq),
            "state_raw_norm": float(self.raw_norm),
            "y_half_width": y_half,
            "y_points": count,
            "y_spacing": dy,
            "max_imaginary_residue": max_imaginary,
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
        return WignerGrid(q_axis, p_axis, values, diagnostics)

    @staticmethod
    def approximate_gkp_wavefunction(
        q: Sequence[float],
        *,
        delta: float,
        kappa: float,
        logical_shift: int = 0,
        tooth_cutoff: int | None = None,
    ) -> np.ndarray:
        """Evaluate the paper's Eq. (2) target wavefunction and normalize it."""

        axis = np.asarray(q, dtype=float)
        peak_width = float(delta)
        envelope = float(kappa)
        shift = int(logical_shift)
        if peak_width <= 0.0 or envelope <= 0.0:
            raise ValueError("delta and kappa must be positive.")
        if shift not in {0, 1}:
            raise ValueError("logical_shift must be zero or one.")
        if tooth_cutoff is None:
            extent = float(np.max(np.abs(axis))) + 5.0 * peak_width
            tooth_cutoff = max(2, int(math.ceil(extent / (2.0 * math.sqrt(math.pi)))) + 1)
        teeth = np.arange(-int(tooth_cutoff), int(tooth_cutoff) + 1, dtype=int)
        centers = (2.0 * teeth + shift) * math.sqrt(math.pi)
        coefficients = np.exp(-0.5 * (envelope * centers) ** 2)
        gaussians = _normalized_gaussian(axis[None, :] - centers[:, None], peak_width)
        wavefunction = np.sum(coefficients[:, None] * gaussians, axis=0).astype(complex)
        norm = float(_TRAP(np.abs(wavefunction) ** 2, axis))
        if norm <= 0.0 or not math.isfinite(norm):
            raise FloatingPointError("approximate GKP target has invalid grid norm.")
        return wavefunction / math.sqrt(norm)

    def fit_approximate_gkp(
        self,
        *,
        logical_shift: int = 0,
        initial: tuple[float, float] | None = None,
    ) -> GKPFitResult:
        """Maximize ``<G(delta,kappa)|rho|G(delta,kappa)>`` on the grid."""

        target_delta = self.parameters.fitted_peak_width
        target_kappa = self.parameters.envelope_kappa
        start = initial or (target_delta, target_kappa)

        def objective(log_parameters: np.ndarray) -> float:
            delta, kappa = np.exp(np.asarray(log_parameters, dtype=float))
            target = self.approximate_gkp_wavefunction(
                self.q,
                delta=float(delta),
                kappa=float(kappa),
                logical_shift=int(logical_shift),
            )
            overlaps = np.asarray(
                [_TRAP(target.conjugate() * branch, self.q) for branch in self.branches]
            )
            fidelity = float(np.sum(np.abs(overlaps) ** 2).real / self.raw_norm)
            return -fidelity

        result = minimize(
            objective,
            np.log(np.asarray(start, dtype=float)),
            method="Nelder-Mead",
            options={"xatol": 2e-8, "fatol": 2e-10, "maxiter": 500},
        )
        delta, kappa = np.exp(result.x)
        fixed_result = minimize_scalar(
            lambda log_delta: objective(
                np.array([float(log_delta), math.log(target_kappa)], dtype=float)
            ),
            bounds=(math.log(target_delta / 2.0), math.log(target_delta * 2.0)),
            method="bounded",
            options={"xatol": 2e-10, "maxiter": 300},
        )
        fixed_delta = float(math.exp(float(fixed_result.x)))
        fixed_fidelity = float(-fixed_result.fun)
        free_fidelity = float(-result.fun)
        return GKPFitResult(
            delta=float(delta),
            kappa=float(kappa),
            fidelity=free_fidelity,
            success=bool(result.success),
            evaluations=int(result.nfev + fixed_result.nfev),
            target_delta=float(target_delta),
            target_kappa=float(target_kappa),
            fixed_kappa_delta=fixed_delta,
            fixed_kappa_fidelity=fixed_fidelity,
            fixed_kappa_fidelity_loss=float(free_fidelity - fixed_fidelity),
        )


def sample_sparse_theta_branches(state: Any, q: Sequence[float]) -> dict[int, np.ndarray]:
    """Sample label-free Gaussian branches of a ``SparseThetaKet`` in canonical q.

    This is a comparison adapter, not part of the independent Eq. (21)/(24)
    construction.  It intentionally fails closed if a descriptor contains a
    theta label box; such states require a separate converged label sum.
    """

    from ...kerr_frames import _atom_params_for_labels
    from ...polynomial_phase import _q_wavefunction_log_prefactor

    axis = _finite_increasing_axis(q, name="canonical q")
    if int(state.num_modes) != 1:
        raise NotImplementedError("the Bjerrum comparison sampler supports one oscillator mode.")
    sampled: dict[int, np.ndarray] = {}
    for bitstring, superposition in state.branches.items():
        log_terms: list[np.ndarray] = []
        for component in superposition.components:
            descriptor = component.state.descriptor
            if descriptor.Xi.shape[1] != 0 or tuple(descriptor.kmax):
                raise NotImplementedError(
                    "Bjerrum theta comparison requires label-free Gaussian descriptors."
                )
            coefficient = complex(component.coefficient)
            if coefficient == 0.0:
                continue
            _mean_q, beta, gamma = _atom_params_for_labels(
                descriptor,
                np.empty(0, dtype=complex),
            )
            precision = complex(descriptor._w_matrix()[0, 0])
            log_coefficient = math.log(abs(coefficient)) + 1.0j * float(np.angle(coefficient))
            log_terms.append(
                log_coefficient
                + _q_wavefunction_log_prefactor(descriptor)
                + gamma
                + complex(beta[0]) * axis
                - 0.5 * precision * axis**2
            )
        if not log_terms:
            raise FloatingPointError(f"theta branch {bitstring} has no nonzero components.")
        sampled[int(bitstring)] = _stable_component_sum(np.stack(log_terms, axis=0))
    return sampled


def _sampled_purity(
    branches: np.ndarray,
    axis: np.ndarray,
    *,
    normalization: float | None = None,
) -> tuple[float, float]:
    sampled_norm = float(_TRAP(np.sum(np.abs(branches) ** 2, axis=0), axis))
    norm = sampled_norm if normalization is None else float(normalization)
    gram = np.empty((branches.shape[0], branches.shape[0]), dtype=complex)
    for left in range(branches.shape[0]):
        for right in range(branches.shape[0]):
            gram[left, right] = _TRAP(
                branches[left].conjugate() * branches[right],
                axis,
            )
    return float(np.sum(np.abs(gram / norm) ** 2).real), sampled_norm


def compare_grid_to_sparse_theta(
    grid: BjerrumGridState,
    theta_state: Any,
    *,
    q_kernel: Sequence[float],
    characteristic_betas: Sequence[Sequence[float]],
    q_integration: Sequence[float] | None = None,
) -> GridThetaComparison:
    """Compare Eq. (24) to an executed ``SparseThetaKet`` on common observables."""

    canonical_q = _finite_increasing_axis(q_kernel, name="q_kernel")
    theta_mapping = sample_sparse_theta_branches(theta_state, canonical_q)
    ordered_bitstrings = tuple(range(grid.dimension))
    if tuple(sorted(theta_mapping)) != ordered_bitstrings:
        raise ValueError("theta state does not contain every Bjerrum qudit branch.")
    theta_branches_q = np.stack([theta_mapping[index] for index in ordered_bitstrings])
    grid_branches_q = grid.branch_wavefunctions(canonical_q)

    betas = tuple(tuple(float(value) for value in beta) for beta in characteristic_betas)
    if any(len(beta) != 2 for beta in betas):
        raise ValueError("every characteristic beta must contain two values.")
    query_betas = ((0.0, 0.0),) + betas
    theta_raw = np.asarray(
        theta_state.characteristic_many(query_betas, normalize=False),
        dtype=complex,
    )
    theta_zero = complex(theta_raw[0])
    if abs(theta_zero.imag) > 1e-10 or theta_zero.real <= 0.0:
        raise FloatingPointError(f"invalid theta zero harmonic {theta_zero!r}.")
    theta_norm = float(theta_zero.real)
    theta_characteristic = tuple(complex(value / theta_norm) for value in theta_raw[1:])

    grid_kernel = grid_branches_q.T @ grid_branches_q.conjugate() / grid.raw_norm
    theta_kernel = theta_branches_q.T @ theta_branches_q.conjugate() / theta_norm
    difference = theta_kernel - grid_kernel
    denominator = float(np.linalg.norm(grid_kernel))
    relative_l2 = float(np.linalg.norm(difference) / denominator)

    grid_density = np.real(np.diag(grid_kernel))
    theta_density = np.real(np.diag(theta_kernel))
    integration_q = grid.q if q_integration is None else _finite_increasing_axis(
        q_integration,
        name="q_integration",
    )
    integration_mapping = sample_sparse_theta_branches(theta_state, integration_q)
    integration_branches = np.stack(
        [integration_mapping[index] for index in ordered_bitstrings]
    )
    theta_purity, _theta_sampled_norm = _sampled_purity(
        integration_branches,
        integration_q,
        normalization=theta_norm,
    )
    grid_characteristic = tuple(grid.characteristic(beta) for beta in betas)

    return GridThetaComparison(
        num_qubits=grid.parameters.num_qubits,
        grid_norm=float(grid.raw_norm),
        theta_norm=theta_norm,
        reduced_kernel_relative_l2=relative_l2,
        reduced_kernel_max_abs=float(np.max(np.abs(difference))),
        homodyne_max_abs=float(np.max(np.abs(grid_density - theta_density))),
        homodyne_l1=float(_TRAP(np.abs(grid_density - theta_density), canonical_q)),
        grid_purity=float(grid.purity()),
        theta_grid_purity=float(theta_purity),
        characteristic_betas=betas,
        grid_characteristic=grid_characteristic,
        theta_characteristic=theta_characteristic,
    )


__all__ = [
    "BjerrumGridState",
    "GKPFitResult",
    "GridThetaComparison",
    "WignerGrid",
    "compare_grid_to_sparse_theta",
    "sample_sparse_theta_branches",
]
