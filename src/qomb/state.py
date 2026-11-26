"""High-level GKPTheta state facade for multimode GKP simulations."""

from __future__ import annotations

import copy as _copy
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from qomb.theta.oracle import (  # noqa: E402
    PureCombState,
    beta_xpxp_hbar2_to_qqpp,
    direct_doubled_charfun,
    direct_doubled_log_norm,
    tensor_product_pure_comb,
)

from .conventions import (
    HBAR,
    p_index,
    q_index,
    qpqp_to_qqpp,
    rescale_coordinate,
)
from .gates import (
    beamsplitter,
    rotation,
    rotation_xpxp,
    squeezer,
    sum_gate,
    validate_symplectic,
)
from .native import (
    characteristic_theta,
    direct_partition_log,
    doubled_theta_parameters,
    linear_marginal_theta,
    raw_linear_marginal_theta,
    theta_partition_log,
)


def _as_1d(values: float | Sequence[float], n: int, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n, float(arr), dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{name} must be scalar or shape ({n},), got {arr.shape}.")
    return arr


def _as_exact_real_array(values, *, name: str) -> np.ndarray:
    """Convert numeric input to real only after refusing imaginary data."""

    try:
        complex_array = np.asarray(values, dtype=complex)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numeric values.") from exc
    if np.any(complex_array.imag != 0.0):
        raise ValueError(f"{name} must be exactly real; imaginary data are not discarded.")
    array = np.asarray(complex_array.real, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def tensor_pure_comb(left: PureCombState, right: PureCombState) -> PureCombState:
    """Tensor two canonical qqpp descriptors without expanding labels."""

    return tensor_product_pure_comb(left, right)


@dataclass(frozen=True)
class MeasurementResult:
    """Summary returned by a homodyne conditioning update."""

    log_probability: complex
    probability: float
    norm_before: complex
    norm_after: complex
    mode: int
    angle: float
    result: float
    backend: str
    stats_before: dict | None = None
    stats_after: dict | None = None


@dataclass
class GKPThetaState:
    """Native pure GKPTheta descriptor with simulator-style convenience methods.

    The wrapped descriptor is the compact theta chart
    ``sum_K exp(c + ell.K + K.Q.K) D(a + Xi K)|G(V)>``.  Query methods use
    native doubled-theta contractions; LCG bridges are optional referees.
    """

    descriptor: PureCombState
    label: str = ""

    @classmethod
    def vacuum(cls, num_modes: int, *, hbar: float = HBAR) -> GKPThetaState:
        if not np.isclose(hbar, HBAR):
            raise ValueError(
                "GKPThetaState stores only public hbar=1 qqpp data; use an explicit "
                "xpxp/hbar=2 adapter at an external boundary."
            )
        return cls(PureCombState.vacuum_like(int(num_modes), np.full(int(num_modes), HBAR / 2.0)))

    @classmethod
    def squeezed_vacuum(
        cls,
        num_modes: int,
        *,
        r: float | Sequence[float] = 0.0,
        vq: float | Sequence[float] | None = None,
    ) -> GKPThetaState:
        n = int(num_modes)
        if vq is None:
            r_arr = _as_1d(r, n, name="r")
            vq_arr = (HBAR / 2.0) * np.exp(-2.0 * r_arr)
        else:
            vq_arr = _as_1d(vq, n, name="vq")
        if np.any(vq_arr <= 0.0) or not np.all(np.isfinite(vq_arr)):
            raise ValueError("all q variances must be positive and finite.")
        return cls(PureCombState.vacuum_like(n, vq_arr))

    @classmethod
    def qunaught(
        cls,
        *,
        beta: float,
        kmax: int,
        spacing: float | None = None,
        offset: float = 0.0,
        quadrature: str = "q",
    ) -> GKPThetaState:
        return cls(
            PureCombState.fock_damped_qunaught(
                beta=float(beta),
                kmax=int(kmax),
                spacing=spacing,
                offset=float(offset),
                quadrature=quadrature,
            ),
            label=f"{quadrature}-qunaught",
        )

    @classmethod
    def product_qunaughts(
        cls,
        num_modes: int,
        *,
        beta: float | Sequence[float],
        kmax: int | Sequence[int],
        quadrature: str | Sequence[str] = "q",
        spacing: float | None = None,
    ) -> GKPThetaState:
        n = int(num_modes)
        betas = _as_1d(beta, n, name="beta")
        kmax_arr = np.asarray(kmax, dtype=int)
        if kmax_arr.ndim == 0:
            kmax_arr = np.full(n, int(kmax_arr), dtype=int)
        if kmax_arr.shape != (n,):
            raise ValueError(f"kmax must be scalar or shape ({n},), got {kmax_arr.shape}.")
        if isinstance(quadrature, str):
            quadratures = [quadrature] * n
        else:
            quadratures = list(quadrature)
        if len(quadratures) != n:
            raise ValueError(f"quadrature must have {n} entries.")
        states = [
            cls.qunaught(beta=float(betas[i]), kmax=int(kmax_arr[i]), spacing=spacing, quadrature=quadratures[i])
            for i in range(n)
        ]
        return cls.tensor_all(states, label="product-qunaughts")

    @classmethod
    def from_descriptor(cls, descriptor: PureCombState, *, label: str = "") -> GKPThetaState:
        if not np.isclose(descriptor.hbar, HBAR):
            raise ValueError("descriptor must use canonical hbar=1 qqpp representation.")
        return cls(_copy.deepcopy(descriptor), label=label)

    @classmethod
    def from_descriptor_xpxp_hbar2(
        cls,
        *,
        a_xpxp: np.ndarray,
        Xi_xpxp: np.ndarray,
        V_xpxp: np.ndarray,
        c: complex,
        ell: np.ndarray,
        Q: np.ndarray,
        kmax: Sequence[int],
        pins: dict[int, float] | None = None,
        label: str = "",
    ) -> GKPThetaState:
        """Explicitly import one historical interleaved ``hbar=2`` descriptor."""

        return cls(
            PureCombState.from_xpxp_hbar2(
                a_xpxp=a_xpxp,
                Xi_xpxp=Xi_xpxp,
                V_xpxp=V_xpxp,
                c=c,
                ell=ell,
                Q=Q,
                kmax=tuple(int(value) for value in kmax),
                pins=pins,
            ),
            label=label,
        )

    @classmethod
    def tensor_all(cls, states: Iterable[GKPThetaState], *, label: str = "") -> GKPThetaState:
        iterator = iter(states)
        try:
            first = next(iterator)
        except StopIteration as exc:
            raise ValueError("tensor_all needs at least one state.") from exc
        out = first.copy()
        for state in iterator:
            out = out.tensor(state)
        out.label = label or out.label
        return out

    @property
    def num_modes(self) -> int:
        return len(self.descriptor.a) // 2

    @property
    def num_labels(self) -> int:
        return self.descriptor.Xi.shape[1]

    @property
    def implicit_ket_terms(self) -> int:
        total = 1
        for kmax in self.descriptor.kmax:
            total *= 2 * int(kmax) + 1
        return int(total)

    @property
    def implicit_doubled_terms(self) -> int:
        params = doubled_theta_parameters(self.descriptor)
        return int(params.implicit_terms)

    @property
    def hbar(self) -> float:
        return float(self.descriptor.hbar)

    @property
    def pinned_modes(self) -> tuple[int, ...]:
        return tuple(sorted(int(mode) for mode in self.descriptor.pins))

    @property
    def descriptor_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, complex, np.ndarray, np.ndarray]:
        """Return copied canonical ``hbar=1``/``qqpp`` descriptor arrays."""

        st = self.descriptor
        return st.a.copy(), st.Xi.copy(), st.V.copy(), complex(st.c), st.ell.copy(), st.Q.copy()

    def descriptor_xpxp_hbar2(self) -> dict[str, object]:
        """Export the descriptor only through the named legacy adapter."""

        return self.descriptor.to_xpxp_hbar2()

    def copy(self) -> GKPThetaState:
        return GKPThetaState(_copy.deepcopy(self.descriptor), label=self.label)

    def tensor(self, other: GKPThetaState) -> GKPThetaState:
        return GKPThetaState(tensor_pure_comb(self.descriptor, other.descriptor), label=self.label)

    def append_gaussian_mode(self, *, r: float = 0.0, vq: float | None = None) -> GKPThetaState:
        variance = (HBAR / 2.0) * np.exp(-2.0 * float(r)) if vq is None else float(vq)
        self.descriptor = self.descriptor.append_gaussian_mode(variance)
        return self

    def append_qunaught(
        self,
        *,
        beta: float,
        kmax: int,
        quadrature: str = "q",
        spacing: float | None = None,
    ) -> GKPThetaState:
        other = self.qunaught(beta=beta, kmax=kmax, quadrature=quadrature, spacing=spacing)
        self.descriptor = tensor_pure_comb(self.descriptor, other.descriptor)
        return self

    def apply_symplectic(self, matrix: np.ndarray, *, check: bool = True) -> GKPThetaState:
        """Apply a canonical qqpp symplectic matrix."""

        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (2 * self.num_modes, 2 * self.num_modes):
            raise ValueError(f"expected {(2 * self.num_modes, 2 * self.num_modes)} matrix, got {matrix.shape}.")
        if check:
            validate_symplectic(matrix)
        self.descriptor.apply_symplectic(matrix)
        return self

    def apply_symplectic_xpxp(self, matrix_xpxp: np.ndarray, *, check: bool = True) -> GKPThetaState:
        """Explicit layout adapter for a legacy interleaved symplectic matrix."""

        matrix = qpqp_to_qqpp(np.asarray(matrix_xpxp, dtype=float))
        return self.apply_symplectic(matrix, check=check)

    def displace(self, displacement_qqpp: Sequence[float]) -> GKPThetaState:
        """Apply a canonical qqpp displacement."""

        delta = np.asarray(displacement_qqpp, dtype=float)
        if delta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected displacement shape {(2 * self.num_modes,)}, got {delta.shape}.")
        self.descriptor.apply_displacement(delta)
        return self

    def displace_xpxp_hbar2(self, displacement_xpxp_hbar2: Sequence[float]) -> GKPThetaState:
        """Explicitly import and apply a historical hbar=2/xpxp displacement."""

        delta = qpqp_to_qqpp(
            rescale_coordinate(
                np.asarray(displacement_xpxp_hbar2, dtype=float),
                hbar_from=2.0,
                hbar_to=HBAR,
            )
        )
        return self.displace(delta)

    def rotate(self, mode: int, angle: float) -> GKPThetaState:
        return self.apply_symplectic(rotation(self.num_modes, mode, angle))

    def squeeze(self, mode: int, r: float) -> GKPThetaState:
        return self.apply_symplectic(squeezer(self.num_modes, mode, r))

    def shear(self, mode: int, shear: float) -> GKPThetaState:
        return self.apply_symplectic(shear(self.num_modes, mode, shear))

    def sum(self, control: int, target: int, gain: float = 1.0) -> GKPThetaState:
        return self.apply_symplectic(sum_gate(self.num_modes, control, target, gain))

    cx = sum

    def beamsplitter(self, mode_a: int, mode_b: int, theta: float) -> GKPThetaState:
        return self.apply_symplectic(beamsplitter(self.num_modes, mode_a, mode_b, theta))

    def with_q_polynomial_phase(
        self,
        coeffs: Sequence[float | complex],
        *,
        mode: int = 0,
        coordinate_scale: float = 1.0,
        phase_scale: float = 1.0,
        label: str = "q-polynomial-phase",
    ):
        """Return a query wrapper for ``exp(i f(q_mode)) |state>``.

        The returned object is intentionally not a ``GKPThetaState`` because a
        finite-width polynomial phase of degree greater than two is not a pure
        Gaussian-comb descriptor.  Cubic phases still have exact native theta
        characteristic contractions through the wrapper.
        """

        from .polynomial_phase import QPolynomialPhaseLayer

        return QPolynomialPhaseLayer.from_coefficients(
            self.copy(),
            coeffs,
            mode=int(mode),
            coordinate_scale=float(coordinate_scale),
            phase_scale=float(phase_scale),
            label=str(label),
        )

    def to_lcg_backend(self, *, include_pins: bool = True):
        """Optional LCG bridge/referee.

        This is deliberately lazy so importing and using ``qomb`` does not
        require the external LCG framework.
        """

        from qomb.theta.oracle import pure_comb_to_code_lattice

        return pure_comb_to_code_lattice(self.descriptor, include_pins=include_pins)

    def log_norm(
        self,
        *,
        backend: str = "theta",
        return_stats: bool = False,
    ):
        """Return the doubled norm log through native theta contraction."""

        backend = str(backend)
        if backend == "direct":
            value = complex(direct_doubled_log_norm(self.descriptor))
            return (value, {"backend": "direct-doubled"}) if return_stats else value
        if backend == "theta":
            return theta_partition_log(self.descriptor, return_stats=return_stats)
        if backend == "enumerate":
            if self.descriptor.pins:
                value = complex(direct_doubled_log_norm(self.descriptor))
            else:
                value = complex(direct_partition_log(self.descriptor))
            return (value, {"backend": "qomb-native-enumerate"}) if return_stats else value
        if backend == "lcg":
            state = self.to_lcg_backend(include_pins=True)
            return state.log_norm_theta(return_stats=return_stats)
        raise ValueError(
            "backend must be 'theta', 'enumerate', 'direct', "
            "or optional 'lcg'."
        )

    def characteristic(
        self,
        beta_qqpp: Sequence[float],
        *,
        backend: str = "theta",
        normalize: bool = True,
        return_stats: bool = False,
    ):
        """Evaluate the Weyl characteristic at a canonical qqpp generator."""

        beta = _as_exact_real_array(beta_qqpp, name="beta_qqpp")
        if beta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected beta shape {(2 * self.num_modes,)}, got {beta.shape}.")
        backend = str(backend)
        if backend == "direct":
            value = complex(direct_doubled_charfun(self.descriptor, beta))
            return (value, {"backend": "direct-doubled"}) if return_stats else value
        if backend == "theta":
            return characteristic_theta(self.descriptor, beta, normalize=normalize, return_stats=return_stats)
        if backend == "enumerate":
            value = complex(direct_doubled_charfun(self.descriptor, beta))
            return (value, {"backend": "qomb-native-enumerate"}) if return_stats else value
        if backend == "lcg":
            state = self.to_lcg_backend(include_pins=True)
            return state.charfun_theta(beta, normalize=normalize, return_stats=return_stats)
        raise ValueError(
            "backend must be 'theta', 'enumerate', 'direct', "
            "or optional 'lcg'."
        )

    characteristic_theta = characteristic

    raw_characteristic = characteristic

    def raw_linear_marginal(
        self,
        coeffs_qqpp: Sequence[float],
        axis: Sequence[float],
        *,
        backend: str = "theta",
        return_stats: bool = False,
    ):
        """Return untouched complex linear-marginal samples.

        The native raw path never real-coerces, sanitizes, clips, or normalizes
        the finite axis window. No optional legacy backend is silently used.
        """

        coeffs = _as_exact_real_array(coeffs_qqpp, name="coeffs_qqpp")
        if coeffs.shape != (2 * self.num_modes,):
            raise ValueError(f"expected coeffs shape {(2 * self.num_modes,)}, got {coeffs.shape}.")
        if str(backend) != "theta":
            raise ValueError("raw linear marginal currently requires backend='theta'.")
        return raw_linear_marginal_theta(
            self.descriptor,
            coeffs,
            np.asarray(axis, dtype=float),
            return_stats=return_stats,
        )

    def raw_quadrature_marginal(
        self,
        mode: int,
        axis: Sequence[float],
        *,
        angle: float = 0.0,
        backend: str = "theta",
        return_stats: bool = False,
    ):
        """Return untouched complex samples for one physical quadrature."""

        coeffs = np.zeros(2 * self.num_modes, dtype=float)
        coeffs[q_index(int(mode), self.num_modes)] = np.cos(float(angle))
        coeffs[p_index(int(mode), self.num_modes)] = np.sin(float(angle))
        return self.raw_linear_marginal(
            coeffs,
            axis,
            backend=backend,
            return_stats=return_stats,
        )

    def characteristic_xpxp_hbar2(
        self,
        beta_xpxp_hbar2: Sequence[float],
        *,
        backend: str = "theta",
        normalize: bool = True,
        return_stats: bool = False,
    ):
        """Explicit legacy-characteristic adapter for hbar=2/xpxp probes."""

        beta = beta_xpxp_hbar2_to_qqpp(np.asarray(beta_xpxp_hbar2, dtype=float))
        return self.characteristic(
            beta,
            backend=backend,
            normalize=normalize,
            return_stats=return_stats,
        )

    def linear_marginal(
        self,
        coeffs_qqpp: Sequence[float],
        axis: Sequence[float],
        *,
        backend: str = "theta",
        return_stats: bool = False,
        **kwargs,
    ):
        """Derived query method for a linear quadrature density."""

        coeffs = _as_exact_real_array(coeffs_qqpp, name="coeffs_qqpp")
        if coeffs.shape != (2 * self.num_modes,):
            raise ValueError(f"expected coeffs shape {(2 * self.num_modes,)}, got {coeffs.shape}.")
        axis_arr = np.asarray(axis, dtype=float)
        if backend == "theta":
            if kwargs:
                unsupported = ", ".join(sorted(kwargs))
                raise TypeError(f"native theta marginal does not accept {unsupported}")
            return linear_marginal_theta(self.descriptor, coeffs, axis_arr, return_stats=return_stats)
        if backend in {"lcg", "grouped"}:
            state = self.to_lcg_backend(include_pins=True)
            return state.linear_marginal(coeffs, axis_arr, return_stats=return_stats, **kwargs)
        raise ValueError("backend must be 'theta' or optional 'lcg'/'grouped'.")

    def linear_marginal_xpxp_hbar2(
        self,
        coeffs_xpxp_hbar2: Sequence[float],
        axis_xpxp_hbar2: Sequence[float],
        *,
        backend: str = "theta",
        return_stats: bool = False,
        **kwargs,
    ):
        """Explicit legacy adapter for a physical hbar=2 linear marginal."""

        coeffs = beta_xpxp_hbar2_to_qqpp(np.asarray(coeffs_xpxp_hbar2, dtype=float))
        # ``beta_xpxp_hbar2_to_qqpp`` already rescales the coefficient
        # contragrediently so that beta_legacy.r_legacy == beta_public.r_public.
        # The observable value therefore remains in the caller's physical
        # units. Rescaling the axis as well applies the hbar length conversion
        # twice and gives a density with caller-axis mass sqrt(2).
        axis = np.asarray(axis_xpxp_hbar2, dtype=float)
        return self.linear_marginal(
            coeffs,
            axis,
            backend=backend,
            return_stats=return_stats,
            **kwargs,
        )

    def quadrature_marginal(
        self,
        mode: int,
        axis: Sequence[float],
        *,
        angle: float = 0.0,
        backend: str = "theta",
        return_stats: bool = False,
        **kwargs,
    ):
        coeffs = np.zeros(2 * self.num_modes, dtype=float)
        coeffs[q_index(int(mode), self.num_modes)] = np.cos(float(angle))
        coeffs[p_index(int(mode), self.num_modes)] = np.sin(float(angle))
        return self.linear_marginal(coeffs, axis, backend=backend, return_stats=return_stats, **kwargs)

    def reveal_logprob(
        self,
        modes: Sequence[int],
        values: Sequence[float],
        *,
        angles: Sequence[float] | float = 0.0,
        backend: str = "theta",
        return_stats: bool = False,
    ):
        """Log probability density for a homodyne transcript as a norm ratio."""

        modes_tuple = tuple(int(mode) for mode in modes)
        values_arr = np.asarray(values, dtype=float)
        if values_arr.shape != (len(modes_tuple),):
            raise ValueError(f"values must have shape ({len(modes_tuple)},), got {values_arr.shape}.")
        angle_arr = _as_1d(angles, len(modes_tuple), name="angles")
        if backend not in {"theta", "enumerate", "direct", "lcg"}:
            raise ValueError("backend must be 'theta', 'enumerate', 'direct', or optional 'lcg'.")
        if backend == "lcg":
            state = self.to_lcg_backend(include_pins=True)
            before_value, before_stats = state.log_norm_theta(return_stats=True)
            active_modes = [mode for mode in range(self.num_modes) if mode not in self.descriptor.pins]
            for original_mode, value, angle in zip(modes_tuple, values_arr, angle_arr):
                if original_mode not in active_modes:
                    raise ValueError(f"mode {original_mode} is already pinned or unavailable.")
                current_mode = active_modes.index(original_mode)
                if abs(float(angle)) > 0.0:
                    state.apply_symplectic(rotation_xpxp(state.num_modes, current_mode, float(angle)))
                state.post_select_homodyne(current_mode, angle=0.0, result=float(value))
                active_modes.pop(current_mode)
            after_value, after_stats = state.log_norm_theta(return_stats=True)
            value = complex(after_value) - complex(before_value)
            if return_stats:
                return value, {"backend": backend, "before": before_stats, "after": after_stats}
            return value

        before_value, before_stats = self.log_norm(
            backend="theta" if backend == "theta" else "direct",
            return_stats=True,
        )
        work = self.copy()
        for original_mode, value, angle in zip(modes_tuple, values_arr, angle_arr):
            if int(original_mode) in work.descriptor.pins:
                raise ValueError(f"mode {original_mode} is already pinned or unavailable.")
            if abs(float(angle)) > 0.0:
                work.rotate(int(original_mode), float(angle))
            work.descriptor.pin_outcome(int(original_mode), float(value))
        after_value, after_stats = work.log_norm(
            backend="theta" if backend == "theta" else "direct",
            return_stats=True,
        )
        value = complex(after_value) - complex(before_value)
        if return_stats:
            return value, {"backend": backend, "before": before_stats, "after": after_stats}
        return value

    def reveal_probability(self, *args, **kwargs) -> float:
        logp = self.reveal_logprob(*args, **kwargs)
        if isinstance(logp, tuple):
            logp = logp[0]
        return float(np.exp(np.real(logp)))

    def condition_homodyne(
        self,
        mode: int,
        result: float,
        *,
        angle: float = 0.0,
        backend: str = "theta",
    ) -> MeasurementResult:
        """Condition the native state by rotating to q and pinning the result."""

        norm_before, stats_before = self.log_norm(backend=backend, return_stats=True)
        logp, reveal_stats = self.reveal_logprob(
            (int(mode),),
            (float(result),),
            angles=(float(angle),),
            backend=backend,
            return_stats=True,
        )
        if abs(float(angle)) > 0.0:
            self.rotate(int(mode), float(angle))
        self.descriptor.pin_outcome(int(mode), float(result))
        norm_after, stats_after = self.log_norm(backend=backend, return_stats=True)
        # Prefer the independently computed reveal ratio, but keep both norms
        # in the return object so tests and callers can audit the update.
        _ = reveal_stats
        return MeasurementResult(
            log_probability=complex(logp),
            probability=float(np.exp(np.real(logp))),
            norm_before=complex(norm_before),
            norm_after=complex(norm_after),
            mode=int(mode),
            angle=float(angle),
            result=float(result),
            backend=str(backend),
            stats_before=stats_before,
            stats_after=stats_after,
        )
