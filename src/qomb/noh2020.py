"""Noh-Girvin-Jiang oscillator codes under additive Gaussian noise.

The paper uses ``hbar=1`` and a modular period ``sqrt(2*pi)``.  This module
keeps the code construction convention independent: ``GKPAnalogCode`` stores
the Gaussian encoding symplectic matrix, decodes physical displacement noise,
and applies the paper's wrapped linear-MMSE recovery.  The same object also
emits normal-form syndrome generators compatible with the Gram-TT scripts.

The finite sums below are deterministic evaluations of the ideal-GKP channel.
Each wrapped-index second moment carries a conservative omitted-tail bound.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from .conventions import (
    HBAR,
    p_index,
    q_index,
    qpqp_to_qqpp,
    qqpp_to_qpqp,
    rescale_generator,
    symplectic_form,
)
from .gates import sum_gate

PAPER_PERIOD = math.sqrt(2.0 * math.pi)


def omega_qqpp(num_modes: int) -> np.ndarray:
    """Return the SSD-style row form ``Omega_row=-J`` in canonical qqpp order."""

    return -symplectic_form(int(num_modes))


def omega_xpxp(num_modes: int) -> np.ndarray:
    """Legacy interleaved row-form adapter for external xpxp inputs only."""

    return qqpp_to_qpqp(omega_qqpp(int(num_modes)))


def modular_period(hbar: float = HBAR) -> float:
    return float(math.sqrt(2.0 * math.pi * float(hbar)))


def logical_cell(hbar: float = HBAR) -> float:
    return float(math.sqrt(math.pi * float(hbar)))


def centered_mod(values: np.ndarray | float, period: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return (arr + 0.5 * float(period)) % float(period) - 0.5 * float(period)


def sum_symplectic(num_modes: int, control: int, target: int, gain: float = 1.0) -> np.ndarray:
    """Return the canonical qqpp SUM gate ``q_t += g q_c, p_c -= g p_t``."""

    return sum_gate(int(num_modes), int(control), int(target), float(gain))


def squeeze_symplectic(num_modes: int, mode: int, scale: float) -> np.ndarray:
    n = int(num_modes)
    m = int(mode)
    if not 0 <= m < n:
        raise ValueError(f"mode {mode} outside 0..{n - 1}.")
    out = np.eye(2 * n, dtype=float)
    out[q_index(m, n), q_index(m, n)] = float(scale)
    out[p_index(m, n), p_index(m, n)] = 1.0 / float(scale)
    return out


@dataclass(frozen=True)
class NormalGenerator:
    """Normal-form modular measurement generator used by Gram-TT cells."""

    name: str
    target_coeffs: np.ndarray
    target_period: float
    target_scale: float
    coupling: np.ndarray
    basis: str
    homodyne_angle: float
    gates: tuple[tuple[float, int, int], ...]

    def to_jsonable(self) -> dict:
        out = asdict(self)
        out["target_coeffs"] = np.asarray(self.target_coeffs, dtype=float).tolist()
        out["coupling"] = np.asarray(self.coupling, dtype=float).tolist()
        out["gates"] = [[float(g), int(c), int(t)] for g, c, t in self.gates]
        return out


def _target_scale_from_coupling(name: str, coupling: np.ndarray, target: np.ndarray) -> float:
    active = np.abs(target) > 1.0e-12
    if not np.any(active):
        raise ValueError(f"{name}: empty target coordinate")
    if np.max(np.abs(coupling[~active]), initial=0.0) > 1.0e-12:
        raise ValueError(f"{name}: coupling has support outside target coordinate")
    ratios = coupling[active] / target[active]
    scale = float(np.mean(ratios))
    if not np.allclose(ratios, scale, atol=1.0e-12, rtol=1.0e-12):
        raise ValueError(f"{name}: coupling is not proportional to target coordinate")
    return scale


def normal_generator_from_s(
    name: str,
    s: np.ndarray,
    *,
    hbar: float = HBAR,
    target_coeffs: Sequence[float],
    target_period: float,
) -> NormalGenerator:
    """Public equivalent of the banked ``_normal_generator_from_s`` helper."""

    s = np.asarray(s, dtype=float)
    target = np.asarray(target_coeffs, dtype=float)
    num_modes = len(s) // 2
    if s.shape != target.shape or len(s) % 2:
        raise ValueError("s and target_coeffs must be equal-length qqpp vectors")
    if not np.isclose(float(hbar), HBAR, atol=1.0e-14, rtol=0.0):
        raise ValueError("normal generators are canonical hbar=1 qqpp objects.")
    ell = logical_cell(hbar)
    g_vec = ell * (omega_qqpp(num_modes) @ s)
    g_norm = float(np.linalg.norm(g_vec))
    if g_norm <= 0.0:
        raise ValueError(f"{name}: zero generator")
    coupling = (ell / g_norm) * (g_vec / g_norm)
    target_scale = _target_scale_from_coupling(name, coupling, target)

    q_part = coupling[:num_modes]
    p_part = coupling[num_modes:]
    q_nonzero = np.flatnonzero(np.abs(q_part) > 1.0e-12)
    p_nonzero = np.flatnonzero(np.abs(p_part) > 1.0e-12)
    aux = num_modes
    if len(q_nonzero) and len(p_nonzero):
        raise NotImplementedError(f"{name}: mixed q/p normal generators are not implemented")
    if len(q_nonzero):
        basis = "p"
        angle = 0.0
        gates = tuple((float(coupling[mode]), int(mode), aux) for mode in q_nonzero)
    elif len(p_nonzero):
        basis = "q"
        angle = float(np.pi / 2.0)
        gates = tuple((-float(coupling[num_modes + mode]), aux, int(mode)) for mode in p_nonzero)
    else:
        raise ValueError(f"{name}: empty generator")
    return NormalGenerator(
        name=name,
        target_coeffs=target,
        target_period=float(target_period),
        target_scale=target_scale,
        coupling=coupling,
        basis=basis,
        homodyne_angle=angle,
        gates=gates,
    )


def normal_generator_for_target(
    name: str, target_coeffs: Sequence[float], *, hbar: float = HBAR
) -> NormalGenerator:
    """Construct a unit-scale normal generator for one q-only or p-only row."""

    target = np.asarray(target_coeffs, dtype=float)
    norm2 = float(target @ target)
    if norm2 <= 0.0:
        raise ValueError(f"{name}: zero target")
    # With g=ell*Omega*s and coupling=ell*g/||g||^2, this choice gives
    # coupling == target exactly.
    s = -(omega_qqpp(len(target) // 2) @ target) / norm2
    return normal_generator_from_s(
        name,
        s,
        hbar=hbar,
        target_coeffs=target,
        target_period=modular_period(hbar),
    )


def normal_generator_for_target_xpxp_hbar2(
    name: str, target_coeffs_xpxp_hbar2: Sequence[float]
) -> NormalGenerator:
    """Explicitly import a historical interleaved/hbar=2 target generator."""

    target_qqpp = qpqp_to_qqpp(
        rescale_generator(np.asarray(target_coeffs_xpxp_hbar2, dtype=float), hbar_from=2.0, hbar_to=HBAR)
    )
    return normal_generator_for_target(name, target_qqpp, hbar=HBAR)


@dataclass(frozen=True)
class GKPAnalogCode:
    """Gaussian encoder plus ideal-GKP wrapped-syndrome recovery."""

    name: str
    encoding_symplectic: np.ndarray
    hbar: float = HBAR

    def __post_init__(self) -> None:
        s = np.asarray(self.encoding_symplectic, dtype=float)
        if s.ndim != 2 or s.shape[0] != s.shape[1] or s.shape[0] % 2:
            raise ValueError("encoding_symplectic must be a square 2N matrix")
        if not np.isclose(float(self.hbar), HBAR, atol=1.0e-14, rtol=0.0):
            raise ValueError("GKPAnalogCode stores canonical hbar=1 qqpp data.")
        omega = omega_qqpp(s.shape[0] // 2)
        if not np.allclose(s @ omega @ s.T, omega, atol=2.0e-11, rtol=2.0e-11):
            raise ValueError(f"{self.name}: encoding matrix is not symplectic")
        object.__setattr__(self, "encoding_symplectic", s)

    @classmethod
    def from_xpxp_hbar2(cls, name: str, encoding_symplectic_xpxp_hbar2: np.ndarray) -> GKPAnalogCode:
        """Import one historical interleaved symplectic matrix explicitly."""

        return cls(name, qpqp_to_qqpp(np.asarray(encoding_symplectic_xpxp_hbar2, dtype=float)), hbar=HBAR)

    @property
    def num_modes(self) -> int:
        return self.encoding_symplectic.shape[0] // 2

    @property
    def decoding_symplectic(self) -> np.ndarray:
        return np.linalg.inv(self.encoding_symplectic)

    @property
    def data_indices(self) -> np.ndarray:
        return np.array([q_index(0, self.num_modes), p_index(0, self.num_modes)], dtype=int)

    @property
    def syndrome_indices(self) -> np.ndarray:
        n = self.num_modes
        return np.concatenate([np.arange(1, n, dtype=int), n + np.arange(1, n, dtype=int)])

    @property
    def syndrome_rows(self) -> np.ndarray:
        """Ancilla quadratures after decoding, as rows acting on physical noise."""

        return self.decoding_symplectic[self.syndrome_indices]

    def normal_generators(self, *, hbar: float = HBAR) -> tuple[NormalGenerator, ...]:
        names = [f"{self.name}_a{mode}_q" for mode in range(1, self.num_modes)]
        names.extend(f"{self.name}_a{mode}_p" for mode in range(1, self.num_modes))
        return tuple(
            normal_generator_for_target(name, row, hbar=hbar)
            for name, row in zip(names, self.syndrome_rows)
        )

    def decoded_covariance(self, sigma: float) -> np.ndarray:
        inv = self.decoding_symplectic
        return float(sigma) ** 2 * (inv @ inv.T)

    def recovery_gain(self, sigma: float, *, measurement_std: float = 0.0) -> np.ndarray:
        cov = self.decoded_covariance(sigma)
        data = self.data_indices
        synd = self.syndrome_indices
        cdy = cov[np.ix_(data, synd)]
        cyy = cov[np.ix_(synd, synd)] + float(measurement_std) ** 2 * np.eye(len(synd))
        return np.linalg.solve(cyy, cdy.T).T

    def decode_displacements(
        self,
        physical_noise: np.ndarray,
        *,
        sigma: float,
        measurement_noise: np.ndarray | None = None,
        measurement_std: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Decode one or many physical canonical qqpp displacement-noise vectors."""

        noise = np.asarray(physical_noise, dtype=float)
        one = noise.ndim == 1
        noise2 = np.atleast_2d(noise)
        if noise2.shape[1] != 2 * self.num_modes:
            raise ValueError("physical_noise has the wrong qqpp width")
        reshaped = noise2 @ self.decoding_symplectic.T
        syndrome = reshaped[:, self.syndrome_indices]
        if measurement_noise is None:
            measurement = np.zeros_like(syndrome)
        else:
            measurement = np.asarray(measurement_noise, dtype=float)
            if measurement.shape != syndrome.shape:
                raise ValueError("measurement_noise must match the syndrome array")
        measured = syndrome + measurement
        wrapped = centered_mod(measured, modular_period(self.hbar))
        if measurement_std is None:
            measurement_std = (
                float(np.std(measurement, ddof=0)) if measurement_noise is not None and measurement.size > 1 else 0.0
            )
        gain = self.recovery_gain(sigma, measurement_std=float(measurement_std))
        logical = reshaped[:, self.data_indices] - wrapped @ gain.T
        out = {
            "reshaped": reshaped,
            "syndrome": syndrome,
            "measured_syndrome": measured,
            "wrapped_syndrome": wrapped,
            "logical_noise": logical,
            "recovery_gain": gain,
        }
        if one:
            return {key: value[0] if value.ndim > 1 else value for key, value in out.items()}
        return out

    def sample_transcripts(
        self,
        sigma: float,
        shots: int,
        rng: np.random.Generator,
        *,
        measurement_std: float = 0.0,
    ) -> dict[str, np.ndarray]:
        physical = rng.normal(0.0, float(sigma), size=(int(shots), 2 * self.num_modes))
        reshaped = physical @ self.decoding_symplectic.T
        syndrome = reshaped[:, self.syndrome_indices]
        measurement = rng.normal(0.0, float(measurement_std), size=syndrome.shape)
        measured = syndrome + measurement
        wrapped = centered_mod(measured, modular_period(self.hbar))
        gain = self.recovery_gain(sigma, measurement_std=measurement_std)
        logical = reshaped[:, self.data_indices] - wrapped @ gain.T
        return {
            "physical_noise": physical,
            "reshaped": reshaped,
            "syndrome": syndrome,
            "measurement_noise": measurement,
            "measured_syndrome": measured,
            "wrapped_syndrome": wrapped,
            "logical_noise": logical,
            "recovery_gain": gain,
        }


def gkp_repetition_code(*, hbar: float = HBAR) -> GKPAnalogCode:
    return GKPAnalogCode("gkp_repetition", sum_symplectic(2, 0, 1), hbar=hbar)


def gkp_two_mode_squeezing_code(gain: float, *, hbar: float = HBAR) -> GKPAnalogCode:
    gain = float(gain)
    if gain < 1.0:
        raise ValueError("gain must be >= 1")
    root_g = math.sqrt(gain)
    root_gm1 = math.sqrt(gain - 1.0)
    s = np.array(
        [
            [root_g, root_gm1, 0.0, 0.0],
            [root_gm1, root_g, 0.0, 0.0],
            [0.0, 0.0, root_g, -root_gm1],
            [0.0, 0.0, -root_gm1, root_g],
        ],
        dtype=float,
    )
    return GKPAnalogCode("gkp_two_mode_squeezing", s, hbar=hbar)


def gkp_squeezed_repetition_code(
    num_modes: int, squeeze: float, *, hbar: float = HBAR
) -> GKPAnalogCode:
    """Paper Appendix C recursive N-mode squeezed-repetition encoder.

    The multiplication order is fixed by the paper's explicit N=2 and N=3
    symplectic matrices; this function reproduces both exactly.
    """

    n = int(num_modes)
    lam = float(squeeze)
    if n < 2 or lam <= 0.0:
        raise ValueError("num_modes must be >=2 and squeeze must be positive")
    if n == 2:
        s = (
            squeeze_symplectic(2, 0, 1.0 / lam)
            @ squeeze_symplectic(2, 1, lam)
            @ sum_symplectic(2, 0, 1)
        )
    else:
        embedded = np.eye(2 * n)
        child_indices = np.concatenate([np.arange(1, n, dtype=int), n + np.arange(1, n, dtype=int)])
        embedded[np.ix_(child_indices, child_indices)] = gkp_squeezed_repetition_code(
            n - 1,
            lam,
            hbar=hbar,
        ).encoding_symplectic
        s = (
            embedded
            @ squeeze_symplectic(n, 1, lam ** (n - 1))
            @ squeeze_symplectic(n, 0, 1.0 / lam)
            @ sum_symplectic(n, 0, 1)
            @ squeeze_symplectic(n, 0, 1.0 / (lam ** (n - 2)))
        )
    return GKPAnalogCode(f"gkp_squeezed_repetition_n{n}", s, hbar=hbar)


@dataclass(frozen=True)
class WrappedMoment:
    second_moment: float
    retained_probability: float
    nmax: int
    omitted_probability: float
    omitted_second_moment_bound: float


def normal_bin_prob(lo: float, hi: float, std: float) -> float:
    if std <= 0.0:
        return 1.0 if lo <= 0.0 <= hi else 0.0
    return float(ndtr(hi / std) - ndtr(lo / std))


def certified_wrapped_index_moment(
    std: float,
    *,
    cell: float = PAPER_PERIOD,
    second_moment_tail: float = 1.0e-14,
) -> WrappedMoment:
    """Return ``E[round(X/cell)^2]`` with a conservative tail certificate."""

    std = float(std)
    cell = float(cell)
    if std <= 0.0:
        return WrappedMoment(0.0, 1.0, 0, 0.0, 0.0)
    nmax = 0
    while True:
        edge = (nmax + 0.5) * cell
        z = edge / std
        q = float(ndtr(-z))
        omitted_probability = 2.0 * q
        phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        # round(|X|/cell)^2 <= 2(X/cell)^2 + 1/2.
        tail_x2 = 2.0 * std * std * (z * phi + q)
        second_bound = 2.0 * tail_x2 / (cell * cell) + 0.5 * omitted_probability
        if second_bound <= second_moment_tail:
            break
        nmax += 1
        if nmax > 100000:
            raise RuntimeError("failed to certify wrapped-index tail")
    second = 0.0
    total = 0.0
    for n in range(-nmax, nmax + 1):
        prob = normal_bin_prob((n - 0.5) * cell, (n + 0.5) * cell, std)
        total += prob
        second += n * n * prob
    return WrappedMoment(
        second_moment=float(second),
        retained_probability=float(total),
        nmax=nmax,
        omitted_probability=float(max(0.0, 1.0 - total)),
        omitted_second_moment_bound=float(second_bound),
    )


def repetition_variances(sigma: float) -> tuple[float, float, WrappedMoment, WrappedMoment]:
    sigma = float(sigma)
    q_moment = certified_wrapped_index_moment(math.sqrt(2.0) * sigma)
    p_moment = certified_wrapped_index_moment(sigma)
    q_var = 0.5 * sigma * sigma + 0.25 * PAPER_PERIOD**2 * q_moment.second_moment
    p_var = sigma * sigma + PAPER_PERIOD**2 * p_moment.second_moment
    return float(q_var), float(p_var), q_moment, p_moment


def two_mode_squeezing_variance(
    sigma: float, gain: float
) -> tuple[float, WrappedMoment]:
    sigma = float(sigma)
    gain = float(gain)
    if gain < 1.0:
        raise ValueError("gain must be >= 1")
    denom = 2.0 * gain - 1.0
    moment = certified_wrapped_index_moment(math.sqrt(denom) * sigma)
    mu_scale = 0.0 if gain == 1.0 else 2.0 * math.sqrt(gain * (gain - 1.0)) / denom * PAPER_PERIOD
    variance = sigma * sigma / denom + mu_scale * mu_scale * moment.second_moment
    return float(variance), moment


def gkp_std_from_db(squeezing_db: float) -> float:
    """Invert ``s_gkp=-10 log10(2 sigma_gkp^2)`` from the paper."""

    return float(math.sqrt(0.5 * 10.0 ** (-float(squeezing_db) / 10.0)))


def noisy_two_mode_squeezing_variance(
    sigma: float, gain: float, sigma_gkp: float
) -> tuple[float, WrappedMoment]:
    """Exact simplification of paper Eq. (S31) for noisy GKP resources."""

    sigma = float(sigma)
    gain = float(gain)
    sigma_gkp = float(sigma_gkp)
    if gain < 1.0 or sigma_gkp < 0.0:
        raise ValueError("gain must be >=1 and sigma_gkp must be nonnegative")
    var_z = (2.0 * gain - 1.0) * sigma * sigma
    var_measure = 2.0 * sigma_gkp * sigma_gkp
    var_total = var_z + var_measure
    covariance = 2.0 * math.sqrt(gain * (gain - 1.0)) * sigma * sigma
    correction = covariance / var_total if var_total > 0.0 else 0.0
    moment = certified_wrapped_index_moment(math.sqrt(var_total))
    innovation = var_z - covariance * covariance / var_total if var_total > 0.0 else 0.0
    variance = innovation + correction * correction * PAPER_PERIOD**2 * moment.second_moment
    return float(max(0.0, variance)), moment


def gain_from_log_lambda(log_lambda: float) -> float:
    lam = math.exp(float(log_lambda))
    return 0.25 * (lam + 1.0 / lam) ** 2


def optimize_gain(
    variance_fn,
    *,
    max_log_lambda: float = 7.0,
    xatol: float = 2.0e-6,
) -> tuple[float, float, float, str]:
    """Minimize a callable ``variance_fn(gain)`` over ``gain>=1``."""

    def objective(x):
        return float(variance_fn(gain_from_log_lambda(x))[0])
    result = minimize_scalar(
        objective,
        bounds=(0.0, float(max_log_lambda)),
        method="bounded",
        options={"xatol": float(xatol)},
    )
    candidates = ((0.0, objective(0.0)), (float(result.x), float(result.fun)))
    log_lambda, variance = min(candidates, key=lambda item: item[1])
    if variance >= objective(0.0) * (1.0 - 2.0e-10):
        log_lambda = 0.0
        variance = objective(0.0)
    return (
        float(variance),
        float(gain_from_log_lambda(log_lambda)),
        float(math.exp(log_lambda)),
        "ok" if result.success else str(result.message),
    )
