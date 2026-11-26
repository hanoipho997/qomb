"""Polynomial q-phase layers for native GKPTheta queries.

The base ``PureCombState`` descriptor is closed under Gaussian operations.
Applying ``exp(i f(q))`` with a polynomial ``f`` of degree greater than two is
not Gaussian-closed at finite peak width, so this module keeps the phase as an
explicit query-layer decoration instead of pretending it is still a pure comb.

For cubic phases, Weyl/characteristic contractions remain exactly native: the
phase difference ``f(q + delta) - f(q)`` is quadratic in q, so every doubled
Gaussian-pair integral is still a quadratic finite-theta contraction.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .conventions import HBAR, qpqp_to_qqpp, rescale_generator
from .native import (
    doubled_theta_parameters,
    logsumexp_complex_flat,
    theta_partition_log_params,
)


def _as_complex_array(values: Sequence[float | complex], *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=complex)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional coefficient array.")
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        raise ValueError(f"{name} contains non-finite entries.")
    return arr


def _trimmed_degree(coeffs: np.ndarray, *, atol: float = 1e-14) -> int:
    for idx in range(len(coeffs) - 1, -1, -1):
        if abs(coeffs[idx]) > float(atol):
            return int(idx)
    return 0


def _q_wavefunction_log_prefactor(state) -> float:
    """Normalization prefactor omitted by the repo q-amplitude exponent."""

    n = len(state.a) // 2
    sign, logdet = np.linalg.slogdet(state._w_matrix().real)
    if sign <= 0:
        raise ValueError("q-wavefunction real precision block is not positive definite.")
    return 0.25 * float(logdet) - 0.25 * n * float(np.log(np.pi))


def _complex_logdet(matrix: np.ndarray) -> complex:
    with np.errstate(divide="ignore", invalid="ignore"):
        sign, logabs = np.linalg.slogdet(np.asarray(matrix, dtype=complex))
    if abs(sign) == 0.0:
        raise np.linalg.LinAlgError("singular Gaussian precision matrix")
    return complex(logabs + np.log(sign))


def _quadratic_from_callable(num_vars: int, func) -> tuple[complex, np.ndarray, np.ndarray]:
    """Recover ``const, linear, quad`` for ``func(z)=c+l.z+z.Q.z``."""

    n = int(num_vars)
    zero = np.zeros(n, dtype=float)
    const = complex(func(zero))
    linear = np.zeros(n, dtype=complex)
    quad = np.zeros((n, n), dtype=complex)
    basis = np.eye(n, dtype=float)
    f_plus = []
    for i in range(n):
        fp = complex(func(basis[i]))
        fm = complex(func(-basis[i]))
        f_plus.append(fp)
        linear[i] = 0.5 * (fp - fm)
        quad[i, i] = 0.5 * (fp + fm - 2.0 * const)
    for i in range(n):
        for j in range(i + 1, n):
            fij = complex(func(basis[i] + basis[j]))
            qij = 0.5 * (fij - f_plus[i] - f_plus[j] + const)
            quad[i, j] = qij
            quad[j, i] = qij
    return const, linear, quad


def _poly_shift_difference(coeffs: np.ndarray, delta: complex) -> np.ndarray:
    """Coefficients of ``f(x + delta) - f(x)`` in powers of x."""

    degree = _trimmed_degree(coeffs)
    out = np.zeros(max(1, degree), dtype=complex)
    for power, coeff in enumerate(coeffs):
        if abs(coeff) == 0.0:
            continue
        for x_power in range(power):
            out[x_power] += coeff * math.comb(power, x_power) * (delta ** (power - x_power))
    return out


@dataclass(frozen=True)
class QPolynomialPhaseLayer:
    """Query wrapper for ``exp(i f(q_mode)) |base>``.

    Parameters
    ----------
    base:
        A ``GKPThetaState``-like object with a ``descriptor`` attribute.
    coeffs:
        Polynomial coefficients ``c_k``.  By default these define
        ``f(q)=sum_k c_k q^k``.  With ``coordinate_scale`` and ``phase_scale``,
        they define ``f(q)=phase_scale * sum_k c_k (q/coordinate_scale)^k``.
    """

    base: object
    coeffs: tuple[complex, ...]
    mode: int = 0
    coordinate_scale: float = 1.0
    phase_scale: float = 1.0
    label: str = "q-polynomial-phase"

    @classmethod
    def from_coefficients(
        cls,
        base,
        coeffs: Sequence[float | complex],
        *,
        mode: int = 0,
        coordinate_scale: float = 1.0,
        phase_scale: float = 1.0,
        label: str = "q-polynomial-phase",
    ) -> QPolynomialPhaseLayer:
        coeff_arr = _as_complex_array(coeffs, name="coeffs")
        scale = float(coordinate_scale)
        if not np.isfinite(scale) or scale == 0.0:
            raise ValueError("coordinate_scale must be finite and non-zero.")
        prefactor = float(phase_scale)
        if not np.isfinite(prefactor):
            raise ValueError("phase_scale must be finite.")
        powers = np.arange(len(coeff_arr), dtype=float)
        effective = prefactor * coeff_arr / (scale ** powers)
        return cls(
            base=base,
            coeffs=tuple(complex(v) for v in effective),
            mode=int(mode),
            coordinate_scale=scale,
            phase_scale=prefactor,
            label=str(label),
        )

    @property
    def descriptor(self):
        return self.base.descriptor

    @property
    def num_modes(self) -> int:
        return len(self.descriptor.a) // 2

    @property
    def hbar(self) -> float:
        return float(self.descriptor.hbar)

    @property
    def effective_coeffs(self) -> np.ndarray:
        return np.asarray(self.coeffs, dtype=complex)

    @property
    def degree(self) -> int:
        return _trimmed_degree(self.effective_coeffs)

    def _validate_unpinned(self) -> None:
        if self.descriptor.pins:
            raise NotImplementedError("q-polynomial phase layer currently supports unpinned states only.")
        if not 0 <= int(self.mode) < self.num_modes:
            raise ValueError(f"mode {self.mode} outside 0..{self.num_modes - 1}.")

    def _atom_params_for_labels(self, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, complex]:
        state = self.descriptor
        labels = np.asarray(labels, dtype=complex)
        if labels.shape != (state.Xi.shape[1],):
            raise ValueError(f"expected label shape {(state.Xi.shape[1],)}, got {labels.shape}.")
        lam = np.asarray(state.a, dtype=complex) + np.asarray(state.Xi, dtype=complex) @ labels
        n_modes = len(state.a) // 2
        lam_q = lam[:n_modes]
        lam_p = lam[n_modes:]
        w_matrix = np.asarray(state._w_matrix(), dtype=complex)
        g_label = (
            state.c
            + labels @ state.ell
            + labels @ np.asarray(state.Q, dtype=complex) @ labels
        )
        beta = lam_q @ w_matrix + 1.0j / state.hbar * lam_p
        gamma = (
            g_label
            - 0.5j / state.hbar * np.sum(lam_p * lam_q)
            - 0.5 * (lam_q @ w_matrix @ lam_q)
        )
        return lam_q, beta, complex(gamma)

    def _pair_log_exact(self, doubled_labels: np.ndarray, beta_qqpp: np.ndarray) -> complex:
        state = self.descriptor
        ket_labels = np.asarray(doubled_labels[0::2], dtype=complex)
        bra_labels = np.asarray(doubled_labels[1::2], dtype=complex)
        _ket_q, ket_beta, ket_gamma = self._atom_params_for_labels(ket_labels)
        _bra_q, bra_beta, bra_gamma = self._atom_params_for_labels(bra_labels)

        beta = np.asarray(beta_qqpp, dtype=complex)
        beta_q = beta[: self.num_modes]
        beta_p = beta[self.num_modes :]
        delta = state.hbar * beta_p
        alpha = np.asarray(state._w_matrix(), dtype=complex)
        precision = alpha + np.conjugate(alpha)

        shift_difference = _poly_shift_difference(self.effective_coeffs, delta[int(self.mode)])
        if len(shift_difference) > 3 and np.max(np.abs(shift_difference[3:])) > 1e-14:
            raise NotImplementedError("exact native contraction requires degree <= 3.")
        diff0 = shift_difference[0] if len(shift_difference) > 0 else 0.0
        diff1 = shift_difference[1] if len(shift_difference) > 1 else 0.0
        diff2 = shift_difference[2] if len(shift_difference) > 2 else 0.0

        ket_shift_const = ket_beta @ delta - 0.5 * (delta @ alpha @ delta)
        midpoint_phase = 1.0j * (beta_q @ delta) / 2.0
        const = (
            np.conjugate(bra_gamma)
            + ket_gamma
            + 2.0 * _q_wavefunction_log_prefactor(state)
            + ket_shift_const
            + midpoint_phase
            + 1.0j * diff0
        )
        linear = np.conjugate(bra_beta) + ket_beta - alpha @ delta + 1.0j * beta_q
        linear = np.asarray(linear, dtype=complex)
        linear[int(self.mode)] += 1.0j * diff1
        precision = np.asarray(precision, dtype=complex)
        precision[int(self.mode), int(self.mode)] -= 2.0j * diff2

        logdet = _complex_logdet(precision)
        gaussian_area = 0.5 * self.num_modes * np.log(2.0 * np.pi) - 0.5 * logdet
        solved = np.linalg.solve(precision, linear)
        return complex(const + gaussian_area + 0.5 * (linear @ solved))

    def _characteristic_log_exact_theta(self, beta_qqpp: np.ndarray, *, return_stats: bool = False):
        self._validate_unpinned()
        if self.degree > 3:
            raise NotImplementedError("native exact polynomial phase characteristic currently supports degree <= 3.")
        params = doubled_theta_parameters(self.descriptor)
        beta = np.asarray(beta_qqpp, dtype=complex)
        const, linear, quad = _quadratic_from_callable(
            params.num_vars,
            lambda z: self._pair_log_exact(z, beta),
        )
        value, stats = theta_partition_log_params(params, const, linear, quad, return_stats=True)
        stats.update(
            {
                "backend": "qomb-native-polynomial-phase",
                "polynomial_phase_degree": int(self.degree),
                "polynomial_phase_mode": int(self.mode),
                "polynomial_phase_exact": True,
            }
        )
        return (value, stats) if return_stats else value

    def _pair_log_quadrature_1d(self, bra_labels: np.ndarray, ket_labels: np.ndarray, beta: np.ndarray, *, gh_points: int) -> complex:
        state = self.descriptor
        if self.num_modes != 1 or int(self.mode) != 0:
            raise NotImplementedError("quadrature fallback currently supports one unpinned phased mode.")
        _ket_q, ket_beta_vec, ket_gamma = self._atom_params_for_labels(ket_labels)
        _bra_q, bra_beta_vec, bra_gamma = self._atom_params_for_labels(bra_labels)
        ket_beta = complex(ket_beta_vec[0])
        bra_beta = complex(bra_beta_vec[0])
        alpha = complex(state._w_matrix()[0, 0])
        beta_q = complex(beta[0])
        beta_p = complex(beta[1])
        delta = state.hbar * beta_p
        diff = _poly_shift_difference(self.effective_coeffs, delta)

        ket_shift_const = ket_beta * delta - 0.5 * alpha * delta * delta
        midpoint_phase = 1.0j * beta_q * delta / 2.0
        const = (
            np.conjugate(bra_gamma)
            + ket_gamma
            + 2.0 * _q_wavefunction_log_prefactor(state)
            + ket_shift_const
            + midpoint_phase
        )
        linear = np.conjugate(bra_beta) + ket_beta - alpha * delta + 1.0j * beta_q
        precision = float((alpha + np.conjugate(alpha)).real)
        if precision <= 0.0:
            raise ValueError("quadrature fallback real precision must be positive.")

        nodes, weights = np.polynomial.hermite.hermgauss(int(gh_points))
        mean = linear.real / precision
        xs = mean + np.sqrt(2.0 / precision) * nodes
        phase_poly = np.zeros_like(xs, dtype=complex)
        for power, coeff in enumerate(diff):
            phase_poly += coeff * (xs ** power)
        residual = np.exp(1.0j * linear.imag * xs + 1.0j * phase_poly)
        total = np.sum(weights * residual)
        if total == 0:
            return -np.inf + 0.0j
        return complex(
            const
            + 0.5 * linear.real * linear.real / precision
            + 0.5 * np.log(2.0 / precision)
            + np.log(abs(total))
            + 1.0j * np.angle(total)
        )

    def _characteristic_log_quadrature(self, beta_qqpp: np.ndarray, *, gh_points: int, return_stats: bool = False):
        self._validate_unpinned()
        state = self.descriptor
        beta = np.asarray(beta_qqpp, dtype=complex)
        labels = state._k_grid()
        pair_logs = []
        for ket in labels:
            for bra in labels:
                pair_logs.append(self._pair_log_quadrature_1d(bra, ket, beta, gh_points=gh_points))
        value = logsumexp_complex_flat(np.asarray(pair_logs, dtype=complex))
        stats = {
            "backend": "qomb-polynomial-phase-quadrature",
            "contraction": "direct-doubled-gauss-hermite",
            "polynomial_phase_degree": int(self.degree),
            "polynomial_phase_mode": int(self.mode),
            "polynomial_phase_exact": False,
            "gh_points": int(gh_points),
            "implicit_terms": int(len(pair_logs)),
        }
        return (value, stats) if return_stats else value

    def log_norm(self, *, backend: str = "theta", return_stats: bool = False):
        """Return the unchanged norm of the unitary phase-decorated state."""

        value = self.base.log_norm(backend=backend, return_stats=return_stats)
        if return_stats:
            log_value, stats = value
            stats = dict(stats)
            stats.update({"polynomial_phase_unitary_norm": True, "polynomial_phase_degree": int(self.degree)})
            return log_value, stats
        return value

    def characteristic(
        self,
        beta_qqpp: Sequence[float],
        *,
        backend: str = "theta",
        normalize: bool = True,
        return_stats: bool = False,
        gh_points: int = 80,
    ):
        """Evaluate the Weyl characteristic of ``exp(i f(q)) |base>``."""

        beta = np.asarray(beta_qqpp, dtype=complex)
        if beta.shape != (2 * self.num_modes,):
            raise ValueError(f"expected beta shape {(2 * self.num_modes,)}, got {beta.shape}.")
        backend = str(backend)
        if backend == "theta":
            log_value, stats = self._characteristic_log_exact_theta(beta, return_stats=True)
        elif backend == "quadrature":
            log_value, stats = self._characteristic_log_quadrature(beta, gh_points=int(gh_points), return_stats=True)
        else:
            raise ValueError("backend must be 'theta' for exact cubic native contraction or 'quadrature' fallback.")
        if normalize:
            log_norm, norm_stats = self.log_norm(backend="theta", return_stats=True)
            log_value -= log_norm
            stats.update({f"norm_{key}": value for key, value in norm_stats.items()})
        out = complex(np.exp(log_value))
        return (out, stats) if return_stats else out

    characteristic_theta = characteristic

    def characteristic_xpxp_hbar2(
        self,
        beta_xpxp_hbar2: Sequence[float],
        **kwargs,
    ):
        """Evaluate one explicitly historical hbar=2/xpxp characteristic probe."""

        beta = qpqp_to_qqpp(
            rescale_generator(
                np.asarray(beta_xpxp_hbar2, dtype=float),
                hbar_from=2.0,
                hbar_to=HBAR,
            )
        )
        return self.characteristic(beta, **kwargs)

    def weyl_sum_expectation(
        self,
        terms: Iterable[tuple[complex, Sequence[float]]],
        *,
        backend: str = "theta",
        gh_points: int = 80,
        return_stats: bool = False,
    ):
        """Evaluate a finite weighted sum of characteristic/Weyl terms."""

        total = 0.0 + 0.0j
        stats_rows = []
        for weight, beta in terms:
            value, stats = self.characteristic(
                beta,
                backend=backend,
                gh_points=gh_points,
                return_stats=True,
            )
            total += complex(weight) * value
            stats_rows.append(stats)
        if return_stats:
            return total, {
                "backend": f"qomb-polynomial-phase-weyl-sum-{backend}",
                "terms": len(stats_rows),
                "term_stats": stats_rows,
            }
        return total


__all__ = ["QPolynomialPhaseLayer"]
