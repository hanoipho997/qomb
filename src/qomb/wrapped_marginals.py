"""Theta-native wrapped marginal extraction from characteristic functions."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .conventions import HBAR, STABILIZER_SHIFT, p_index, q_index
from .state import GKPThetaState

DEFAULT_GKP_CELL_PERIOD = STABILIZER_SHIFT


@dataclass(frozen=True)
class WrappedMarginal:
    """One wrapped unit-cell marginal reconstructed from Fourier moments.

    ``axis`` is the dimensionless wrapped coordinate ``x = y / period`` on
    ``[-1/2, 1/2)``.  ``density`` integrates to one over this unit interval.
    ``coefficients`` use the convention
    ``density(x) = sum_n coefficients[n] exp(i 2 pi n x)``.
    """

    axis: np.ndarray
    density: np.ndarray
    harmonics: np.ndarray
    coefficients: np.ndarray
    period: float
    mode: int
    quadrature: str
    stats: dict[str, Any]

    @property
    def dx(self) -> float:
        return float(self.axis[1] - self.axis[0]) if self.axis.size > 1 else 1.0

    @property
    def normalization(self) -> float:
        return float(np.sum(np.asarray(self.density, dtype=float)) * self.dx)

    @property
    def physical_axis(self) -> np.ndarray:
        """Wrapped coordinate in the original quadrature units."""

        return float(self.period) * np.asarray(self.axis, dtype=float)

    @property
    def physical_density(self) -> np.ndarray:
        """Density per unit of the original quadrature coordinate."""

        return np.asarray(self.density, dtype=float) / float(self.period)


def _num_modes(state: Any) -> int:
    if hasattr(state, "num_modes"):
        return int(state.num_modes)
    if hasattr(state, "descriptor") and hasattr(state.descriptor, "a"):
        return int(len(state.descriptor.a) // 2)
    if hasattr(state, "a"):
        return int(len(state.a) // 2)
    raise TypeError(f"state of type {type(state)!r} does not expose a mode count.")


def _as_state_with_characteristic(state: Any) -> Any:
    if hasattr(state, "characteristic"):
        return state
    if hasattr(state, "a") and hasattr(state, "Xi") and hasattr(state, "V"):
        return GKPThetaState.from_descriptor(state, label="wrapped-marginal-descriptor")
    raise TypeError(f"state of type {type(state)!r} does not expose characteristic().")


def _quadrature_coeffs(*, num_modes: int, mode: int, quadrature: str) -> np.ndarray:
    q = str(quadrature).lower()
    if q in {"q", "x", "position"}:
        index = q_index(int(mode), int(num_modes))
    elif q in {"p", "momentum"}:
        index = p_index(int(mode), int(num_modes))
    else:
        raise ValueError("quadrature must be 'q' or 'p'.")
    coeffs = np.zeros(2 * int(num_modes), dtype=float)
    coeffs[index] = 1.0
    return coeffs


def _characteristic_value(
    state: Any,
    beta: np.ndarray,
    *,
    backend: str | None,
    normalize: bool,
) -> complex:
    method = getattr(state, "characteristic")
    if isinstance(state, GKPThetaState):
        kwargs: dict[str, Any] = {"normalize": bool(normalize)}
        if backend is not None:
            kwargs["backend"] = str(backend)
        return complex(method(beta, **kwargs))
    try:
        return complex(method(beta, normalize=bool(normalize)))
    except TypeError:
        return complex(method(beta))


def wrapped_marginal_from_characteristic(
    state: Any,
    *,
    axis: str = "q",
    angle: float | None = None,
    mode: int = 0,
    nF: int = 64,
    grid_n: int = 1024,
    period: float = DEFAULT_GKP_CELL_PERIOD,
    backend: str | None = "theta",
    normalize_characteristic: bool = True,
    normalize_density: bool = True,
    clip_negative: bool = False,
    label: str = "theta-native-wrapped-characteristic",
) -> WrappedMarginal:
    """Reconstruct a wrapped quadrature marginal from displacement moments.

    If ``y`` is the selected quadrature and ``x = y / period mod 1``, then
    the Fourier coefficient of the wrapped density is
    ``E[exp(-i 2 pi n x)] = chi(-2 pi n coeffs / period)``.
    """

    if int(nF) < 0:
        raise ValueError("nF must be nonnegative.")
    if int(grid_n) <= 0:
        raise ValueError("grid_n must be positive.")
    if float(period) <= 0.0 or not math.isfinite(float(period)):
        raise ValueError("period must be positive and finite.")

    wrapped_state = _as_state_with_characteristic(state)
    n_modes = _num_modes(wrapped_state)
    if int(mode) < 0 or int(mode) >= n_modes:
        raise ValueError(f"mode must be in [0, {n_modes}), got {mode}.")
    if angle is None:
        axis_value = str(axis).lower()
        if axis_value in {"q", "x", "position"}:
            quadrature = "q"
        elif axis_value in {"p", "momentum"}:
            quadrature = "p"
        else:
            raise ValueError("axis must be 'q' or 'p'.")
        coeffs_qqpp = _quadrature_coeffs(
            num_modes=n_modes,
            mode=int(mode),
            quadrature=quadrature,
        )
        angle_value = 0.0 if quadrature == "q" else 0.5 * math.pi
    else:
        angle_value = float(angle)
        if not math.isfinite(angle_value):
            raise ValueError("homodyne angle must be finite.")
        quadrature = "rotated"
        coeffs_qqpp = np.zeros(2 * n_modes, dtype=float)
        coeffs_qqpp[q_index(int(mode), n_modes)] = math.cos(angle_value)
        coeffs_qqpp[p_index(int(mode), n_modes)] = math.sin(angle_value)
    harmonics = np.arange(-int(nF), int(nF) + 1, dtype=int)
    betas = np.asarray(
        [
            -2.0 * math.pi * int(harmonic) * coeffs_qqpp / float(period)
            for harmonic in harmonics
        ],
        dtype=float,
    )
    batch_stats: dict[str, Any] | None = None
    if hasattr(wrapped_state, "characteristic_many"):
        try:
            batch_result = wrapped_state.characteristic_many(
                betas,
                normalize=bool(normalize_characteristic),
                return_stats=True,
            )
        except TypeError:
            batch_result = wrapped_state.characteristic_many(
                betas,
                normalize=bool(normalize_characteristic),
            )
        if isinstance(batch_result, tuple) and len(batch_result) == 2:
            coefficients, batch_stats = batch_result
        else:
            coefficients = batch_result
        coefficients = np.asarray(coefficients, dtype=complex)
    else:
        coefficients = np.empty(harmonics.size, dtype=complex)
        for idx, beta in enumerate(betas):
            coefficients[idx] = _characteristic_value(
                wrapped_state,
                beta,
                backend=backend,
                normalize=bool(normalize_characteristic),
            )
    max_abs_imag_coeff_symmetry_error = 0.0
    if int(nF) >= 1:
        for harmonic in range(1, int(nF) + 1):
            pos = coefficients[int(nF) + harmonic]
            neg = coefficients[int(nF) - harmonic]
            max_abs_imag_coeff_symmetry_error = max(
                max_abs_imag_coeff_symmetry_error,
                abs(neg - np.conjugate(pos)),
            )

    unit_axis = np.linspace(-0.5, 0.5, int(grid_n), endpoint=False)
    phases = np.exp(2.0j * math.pi * np.outer(unit_axis, harmonics.astype(float)))
    complex_density = phases @ coefficients
    raw_density = np.real(complex_density)
    dx = 1.0 / float(grid_n)
    negative_mass = float(np.sum(np.maximum(-raw_density, 0.0)) * dx)
    if clip_negative:
        density = np.maximum(raw_density, 0.0)
    else:
        density = raw_density
    normalization_before = float(np.sum(density) * dx)
    if normalize_density:
        if normalization_before <= 0.0 or not np.isfinite(normalization_before):
            raise FloatingPointError(f"wrapped density has non-positive area {normalization_before}.")
        density = density / normalization_before
    stats = {
        "backend": "qomb-native-wrapped-characteristic",
        "label": str(label),
        "quadrature": quadrature,
        "angle": angle_value,
        "mode": int(mode),
        "nF": int(nF),
        "grid_n": int(grid_n),
        "period": float(period),
        "hbar": float(getattr(wrapped_state, "hbar", HBAR)),
        "characteristic_backend": backend if backend is not None else "state-default",
        "normalize_characteristic": bool(normalize_characteristic),
        "normalize_density": bool(normalize_density),
        "clip_negative": bool(clip_negative),
        "normalization_before": normalization_before,
        "normalization_after": float(np.sum(density) * dx),
        "negative_mass_before_clip": negative_mass,
        "min_density_before_clip": float(np.min(raw_density)),
        "max_density_before_clip": float(np.max(raw_density)),
        "max_imag_density": float(np.max(np.abs(np.imag(complex_density)))),
        "max_coeff_conjugate_symmetry_error": float(max_abs_imag_coeff_symmetry_error),
        "coefficient_zero": {
            "real": float(coefficients[int(nF)].real),
            "imag": float(coefficients[int(nF)].imag),
        },
        "characteristic_batch": batch_stats,
    }
    return WrappedMarginal(
        axis=unit_axis,
        density=np.asarray(density, dtype=float),
        harmonics=harmonics,
        coefficients=coefficients,
        period=float(period),
        mode=int(mode),
        quadrature=quadrature,
        stats=stats,
    )


def wrapped_marginal_from_characteristic_mixture(
    weighted_states: Iterable[tuple[float, Any]],
    *,
    axis: str = "q",
    angle: float | None = None,
    mode: int = 0,
    nF: int = 64,
    grid_n: int = 1024,
    period: float = DEFAULT_GKP_CELL_PERIOD,
    backend: str | None = "theta",
    normalize_weights: bool = True,
    clip_negative: bool = False,
    label: str = "theta-native-wrapped-characteristic-mixture",
) -> WrappedMarginal:
    """Weighted nonselective wrapped marginal from branch characteristic data."""

    rows = [(float(weight), state) for weight, state in weighted_states]
    if not rows:
        raise ValueError("weighted_states must be nonempty.")
    total = float(sum(weight for weight, _state in rows))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("weighted state probabilities must have positive finite sum.")
    weights = [weight / total if normalize_weights else weight for weight, _state in rows]
    marginals = [
        wrapped_marginal_from_characteristic(
            state,
            axis=axis,
            angle=angle,
            mode=mode,
            nF=nF,
            grid_n=grid_n,
            period=period,
            backend=backend,
            normalize_characteristic=True,
            normalize_density=False,
            clip_negative=False,
            label=f"{label}:component",
        )
        for _weight, state in rows
    ]
    density = np.sum([weight * marginal.density for weight, marginal in zip(weights, marginals)], axis=0)
    coefficients = np.sum([weight * marginal.coefficients for weight, marginal in zip(weights, marginals)], axis=0)
    dx = 1.0 / float(grid_n)
    negative_mass = float(np.sum(np.maximum(-density, 0.0)) * dx)
    if clip_negative:
        density = np.maximum(density, 0.0)
    normalization_before = float(np.sum(density) * dx)
    if normalization_before <= 0.0 or not np.isfinite(normalization_before):
        raise FloatingPointError(f"wrapped mixture density has non-positive area {normalization_before}.")
    density = density / normalization_before
    stats = {
        "backend": "qomb-native-wrapped-characteristic-mixture",
        "label": str(label),
        "component_count": int(len(rows)),
        "weight_sum_input": total,
        "normalize_weights": bool(normalize_weights),
        "quadrature": marginals[0].quadrature,
        "angle": marginals[0].stats.get("angle"),
        "mode": int(mode),
        "nF": int(nF),
        "grid_n": int(grid_n),
        "period": float(period),
        "characteristic_backend": backend if backend is not None else "state-default",
        "clip_negative": bool(clip_negative),
        "negative_mass_before_clip": negative_mass,
        "normalization_before": normalization_before,
        "normalization_after": float(np.sum(density) * dx),
        "max_component_negative_mass": float(
            max(component.stats["negative_mass_before_clip"] for component in marginals)
        ),
    }
    return WrappedMarginal(
        axis=marginals[0].axis,
        density=np.asarray(density, dtype=float),
        harmonics=marginals[0].harmonics,
        coefficients=np.asarray(coefficients, dtype=complex),
        period=float(period),
        mode=int(mode),
        quadrature=marginals[0].quadrature,
        stats=stats,
    )


def wrapped_marginal_from_branches(
    branches: Iterable[Any],
    *,
    axis: str = "q",
    angle: float | None = None,
    mode: int = 0,
    nF: int = 64,
    grid_n: int = 1024,
    period: float = DEFAULT_GKP_CELL_PERIOD,
    backend: str | None = "theta",
    clip_negative: bool = False,
) -> WrappedMarginal:
    """Convenience wrapper for ``ThetaBranch`` iterables."""

    weighted = []
    for branch in branches:
        if not hasattr(branch, "probability") or not hasattr(branch, "state"):
            raise TypeError("branches must expose probability and state attributes.")
        weighted.append((float(branch.probability), branch.state))
    return wrapped_marginal_from_characteristic_mixture(
        weighted,
        axis=axis,
        angle=angle,
        mode=mode,
        nF=nF,
        grid_n=grid_n,
        period=period,
        backend=backend,
        normalize_weights=True,
        clip_negative=clip_negative,
        label="theta-native-wrapped-characteristic-branches",
    )


def wrapped_gaussian_unit_density(
    unit_axis: Sequence[float],
    *,
    mean: float,
    variance: float,
    period: float = DEFAULT_GKP_CELL_PERIOD,
    image_cut: int = 8,
) -> np.ndarray:
    """Analytic wrapped Gaussian density on the unit cell."""

    x = np.asarray(unit_axis, dtype=float)
    var = float(variance)
    if var <= 0.0 or not math.isfinite(var):
        raise ValueError("variance must be positive and finite.")
    t = float(period)
    pref = t / math.sqrt(2.0 * math.pi * var)
    density = np.zeros_like(x, dtype=float)
    for image in range(-int(image_cut), int(image_cut) + 1):
        y = t * (x + float(image))
        density += pref * np.exp(-0.5 * (y - float(mean)) ** 2 / var)
    return density


def periodize_linear_density_to_unit_cell(
    linear_axis: Sequence[float],
    linear_density: Sequence[float],
    *,
    period: float = DEFAULT_GKP_CELL_PERIOD,
    grid_n: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram a converged linear density onto the wrapped unit cell.

    This is a referee helper only; production wrapped marginals should use
    ``wrapped_marginal_from_characteristic``.
    """

    axis = np.asarray(linear_axis, dtype=float)
    density = np.asarray(linear_density, dtype=float)
    if axis.ndim != 1 or density.shape != axis.shape:
        raise ValueError("linear_axis and linear_density must be same-shape one-dimensional arrays.")
    if axis.size < 2:
        raise ValueError("linear_axis must contain at least two samples.")
    dx = float(axis[1] - axis[0])
    if dx <= 0.0 or not np.allclose(np.diff(axis), dx, rtol=1e-4, atol=1e-10):
        raise ValueError("linear_axis must be uniformly increasing.")
    unit = ((axis / float(period) + 0.5) % 1.0) - 0.5
    edges = np.linspace(-0.5, 0.5, int(grid_n) + 1)
    mass, _ = np.histogram(unit, bins=edges, weights=np.maximum(density, 0.0) * dx)
    unit_axis = 0.5 * (edges[:-1] + edges[1:])
    density_unit = mass / float(edges[1] - edges[0])
    area = float(np.sum(density_unit) * (edges[1] - edges[0]))
    if area > 0.0:
        density_unit = density_unit / area
    return unit_axis, density_unit


__all__ = [
    "DEFAULT_GKP_CELL_PERIOD",
    "WrappedMarginal",
    "periodize_linear_density_to_unit_cell",
    "wrapped_gaussian_unit_density",
    "wrapped_marginal_from_branches",
    "wrapped_marginal_from_characteristic",
    "wrapped_marginal_from_characteristic_mixture",
]
