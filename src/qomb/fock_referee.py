"""Small dense-Fock referees for theta trajectory primitives.

These helpers are deliberately narrow and low-cutoff.  They are meant to
validate signs, Kraus normalization, and feedback semantics for simple states
before running larger theta-native trajectory campaigns.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as la

from .conventions import HBAR, rescale_coordinate, rescale_generator

_LEGACY_HBAR = 2.0


def annihilation_matrix(cutoff: int) -> np.ndarray:
    dim = int(cutoff)
    if dim < 2:
        raise ValueError("cutoff must be at least 2.")
    out = np.zeros((dim, dim), dtype=complex)
    for n in range(1, dim):
        out[n - 1, n] = math.sqrt(n)
    return out


def quadrature_matrix(cutoff: int, quadrature: str) -> np.ndarray:
    """Canonical hbar=1 quadrature matrix in the public q/p convention."""

    a = annihilation_matrix(int(cutoff))
    adag = a.conjugate().T
    scale = math.sqrt(HBAR / 2.0)
    value = str(quadrature).lower()
    if value in {"q", "x"}:
        return scale * (a + adag)
    if value in {"p", "momentum"}:
        return -1.0j * scale * (a - adag)
    raise ValueError("quadrature must be 'q' or 'p'.")


def quadrature_matrix_xpxp_hbar2(cutoff: int, quadrature: str) -> np.ndarray:
    """Explicit legacy hbar=2 single-mode quadrature adapter."""

    return np.asarray(
        rescale_coordinate(
            quadrature_matrix(cutoff, quadrature), hbar_from=HBAR, hbar_to=_LEGACY_HBAR
        ),
        dtype=complex,
    )


def q_squeezed_vacuum(cutoff: int, r: float) -> np.ndarray:
    """Return ``S(r)|0>`` with public hbar=1 and positive ``r`` q-squeezing."""

    a = annihilation_matrix(int(cutoff))
    adag = a.conjugate().T
    squeeze = la.expm(0.5 * float(r) * (a @ a - adag @ adag))
    ket = squeeze[:, 0].astype(complex)
    norm = float(la.norm(ket))
    if norm <= 0.0 or not np.isfinite(norm):
        raise FloatingPointError("invalid squeezed-vacuum Fock norm.")
    return ket / norm


def finite_gkp_codeword(
    cutoff: int,
    *,
    logical: int = 0,
    d: int = 2,
    kmax: int = 1,
    kappa: float = 0.18,
    peak_r: float = 0.8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Low-cutoff Fock approximation to the repo finite-energy GKP codeword.

    This mirrors ``zak_chart.single_mode_codeword`` for one mode in the
    public hbar=1 convention: a q-comb with period ``d*sqrt(2*pi*hbar/d)``,
    q-peak variance ``exp(-2*peak_r)``, and finite-energy envelope
    ``exp[-(kappa*period*k)^2/2]``.  It is deliberately a referee for small
    anchor points, not a scalable simulator backend.
    """

    dim = int(cutoff)
    code_dim = int(d)
    logical_label = int(logical)
    tooth_cutoff = int(kmax)
    if dim < 2:
        raise ValueError("cutoff must be at least 2.")
    if code_dim <= 0:
        raise ValueError("d must be a positive integer.")
    if not 0 <= logical_label < code_dim:
        raise ValueError("logical label must lie in 0..d-1.")
    if tooth_cutoff < 0:
        raise ValueError("kmax must be nonnegative.")
    if float(kappa) < 0.0 or not np.isfinite(float(kappa)):
        raise ValueError("kappa must be a finite nonnegative value.")
    if not np.isfinite(float(peak_r)):
        raise ValueError("peak_r must be finite.")

    ell = math.sqrt(2.0 * math.pi * HBAR / code_dim)
    period = float(code_dim) * ell
    core = q_squeezed_vacuum(dim, float(peak_r))
    ket = np.zeros(dim, dtype=complex)
    teeth: list[int] = []
    centers: list[float] = []
    weights: list[float] = []
    unitarity_errors: list[float] = []
    eye = np.eye(dim, dtype=complex)

    for tooth in range(-tooth_cutoff, tooth_cutoff + 1):
        center = logical_label * ell + period * tooth
        weight = math.exp(-0.5 * (float(kappa) * period * tooth) ** 2)
        if abs(center) < 1.0e-15:
            shifted = core
            unitarity_error = 0.0
        else:
            displacement = weyl_operator(dim, (0.0, -center / HBAR))
            shifted = displacement @ core
            unitarity_error = float(la.norm(displacement.conjugate().T @ displacement - eye, ord=2))
        ket += complex(weight) * shifted
        teeth.append(int(tooth))
        centers.append(float(center))
        weights.append(float(weight))
        unitarity_errors.append(float(unitarity_error))

    raw_norm = float(la.norm(ket))
    if raw_norm <= 0.0 or not np.isfinite(raw_norm):
        raise FloatingPointError("invalid finite-GKP Fock norm.")
    normalized = ket / raw_norm
    diagnostics = {
        "target": "finite_gkp_codeword",
        "cutoff": dim,
        "d": code_dim,
        "logical": logical_label,
        "kmax": tooth_cutoff,
        "kappa": float(kappa),
        "peak_r": float(peak_r),
        "ell": float(ell),
        "period": float(period),
        "teeth": teeth,
        "centers": centers,
        "weights": weights,
        "raw_norm": raw_norm,
        "top_4_population": float(np.sum(np.abs(normalized[-4:]) ** 2)),
        "max_displacement_unitarity_error": float(max(unitarity_errors, default=0.0)),
    }
    return normalized, diagnostics


def ket_to_density(ket: np.ndarray) -> np.ndarray:
    vec = np.asarray(ket, dtype=complex)
    norm = float(la.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        raise FloatingPointError("invalid ket norm.")
    vec = vec / norm
    return np.outer(vec, vec.conjugate())


def _hermitian_function(matrix: np.ndarray, func) -> np.ndarray:
    evals, evecs = la.eigh(np.asarray(matrix, dtype=complex))
    return (evecs * func(evals)) @ evecs.conjugate().T


def tls_readout_kraus(
    cutoff: int,
    *,
    frequency: float,
    phase: float = 0.0,
    outcome: str,
    quadrature: str = "q",
) -> np.ndarray:
    generator = float(frequency) * quadrature_matrix(int(cutoff), str(quadrature))
    generator = generator + float(phase) * np.eye(int(cutoff), dtype=complex)
    value = str(outcome).lower()
    if value == "g":
        return _hermitian_function(generator, np.sin)
    if value == "e":
        return _hermitian_function(generator, np.cos)
    raise ValueError("outcome must be 'g' or 'e'.")


def weyl_operator(cutoff: int, beta_qqpp: Sequence[float]) -> np.ndarray:
    """Canonical hbar=1 single-mode Weyl ``exp(i beta_q q + i beta_p p)``."""

    beta = np.asarray(beta_qqpp, dtype=float)
    if beta.shape != (2,):
        raise ValueError("single-mode Fock referee expects beta shape (2,).")
    q = quadrature_matrix(int(cutoff), "q")
    p = quadrature_matrix(int(cutoff), "p")
    return la.expm(1.0j * (float(beta[0]) * q + float(beta[1]) * p))


def weyl_operator_xpxp_hbar2(cutoff: int, beta_xpxp_hbar2: Sequence[float]) -> np.ndarray:
    """Evaluate one explicitly historical hbar=2/xpxp Weyl generator."""

    beta_qqpp = rescale_generator(
        np.asarray(beta_xpxp_hbar2, dtype=float), hbar_from=_LEGACY_HBAR, hbar_to=HBAR
    )
    return weyl_operator(cutoff, beta_qqpp)


def displacement_beta_for_axis(*, axis: str, displacement: float) -> tuple[float, float]:
    """Canonical hbar=1 generator for a physical q/p displacement."""

    value = str(axis).lower()
    if value in {"q", "x"}:
        return (0.0, -float(displacement) / HBAR)
    if value in {"p", "momentum"}:
        return (float(displacement) / HBAR, 0.0)
    raise ValueError("axis must be 'q' or 'p'.")


def displacement_beta_for_axis_xpxp_hbar2(
    *, axis: str, displacement_xpxp_hbar2: float
) -> tuple[float, float]:
    """Return the explicitly historical hbar=2 generator for a displacement."""

    displacement_qqpp = float(
        rescale_coordinate(displacement_xpxp_hbar2, hbar_from=_LEGACY_HBAR, hbar_to=HBAR)
    )
    beta_qqpp = np.asarray(
        displacement_beta_for_axis(axis=axis, displacement=displacement_qqpp), dtype=float
    )
    beta_xpxp_hbar2 = rescale_generator(
        beta_qqpp, hbar_from=HBAR, hbar_to=_LEGACY_HBAR
    )
    return tuple(float(value) for value in beta_xpxp_hbar2)


def characteristic(rho: np.ndarray, beta_qqpp: Sequence[float]) -> complex:
    """Canonical hbar=1 single-mode Weyl characteristic function."""

    op = weyl_operator(np.asarray(rho).shape[0], beta_qqpp)
    return complex(np.trace(op @ np.asarray(rho, dtype=complex)))


def characteristic_xpxp_hbar2(rho: np.ndarray, beta_xpxp_hbar2: Sequence[float]) -> complex:
    """Evaluate a characteristic probe at an explicit legacy hbar=2 boundary."""

    return characteristic(
        rho,
        rescale_generator(
            np.asarray(beta_xpxp_hbar2, dtype=float), hbar_from=_LEGACY_HBAR, hbar_to=HBAR
        ),
    )


def _outcome_sign(label: str) -> float:
    value = str(label)
    if value == "g":
        return -1.0
    if value == "e":
        return 1.0
    raise ValueError("outcome must be 'g' or 'e'.")


@dataclass(frozen=True)
class FockTLSOutcome:
    label: str
    actual: str
    reported: str
    fault_kind: str
    fault_probability: float

    @property
    def reported_sign(self) -> float:
        return _outcome_sign(self.reported)


@dataclass(frozen=True)
class FockTLSResult:
    rho: np.ndarray
    outcome: FockTLSOutcome
    probability: float
    base_probability: float
    trace_error: float


@dataclass(frozen=True)
class FaultyTLSFockStep:
    """Dense-Fock version of ``FaultySiegeleTLSReadoutStep``."""

    cutoff: int
    frequency: float
    phase: float = 0.0
    quadrature: str = "q"
    p_BF: float = 0.0
    p_PF: float | None = None
    feedback_axis: str = "q"
    feedback_gain: float = 0.0

    def __post_init__(self) -> None:
        if int(self.cutoff) < 2:
            raise ValueError("cutoff must be at least 2.")
        self.fault_probabilities()

    @classmethod
    def from_xpxp_hbar2(
        cls,
        cutoff: int,
        frequency_xpxp_hbar2: float,
        *,
        feedback_gain_xpxp_hbar2: float = 0.0,
        **kwargs,
    ) -> FaultyTLSFockStep:
        """Explicitly import legacy hbar=2 readout/feedback lengths."""

        return cls(
            cutoff=int(cutoff),
            frequency=float(
                rescale_generator(
                    frequency_xpxp_hbar2, hbar_from=_LEGACY_HBAR, hbar_to=HBAR
                )
            ),
            feedback_gain=float(
                rescale_coordinate(
                    feedback_gain_xpxp_hbar2, hbar_from=_LEGACY_HBAR, hbar_to=HBAR
                )
            ),
            **kwargs,
        )

    def fault_probabilities(self) -> dict[str, float]:
        p_bf = float(self.p_BF)
        p_pf = 0.5 * p_bf if self.p_PF is None else float(self.p_PF)
        if p_bf < 0.0 or p_pf < 0.0 or not np.isfinite(p_bf) or not np.isfinite(p_pf):
            raise ValueError("p_BF and p_PF must be nonnegative and finite.")
        if p_bf + p_pf > 1.0 + 1.0e-15:
            raise ValueError("p_BF + p_PF must be <= 1.")
        return {
            "none": max(0.0, 1.0 - p_bf - p_pf),
            "bit_flip": p_bf,
            "phase_flip": p_pf,
        }

    @staticmethod
    def _flipped(label: str) -> str:
        return "e" if str(label) == "g" else "g"

    def outcomes(self) -> tuple[FockTLSOutcome, ...]:
        faults = self.fault_probabilities()
        rows: list[FockTLSOutcome] = []
        if faults["none"] > 0.0:
            rows.extend(FockTLSOutcome(actual, actual, actual, "none", faults["none"]) for actual in ("g", "e"))
        if faults["bit_flip"] > 0.0:
            rows.extend(
                FockTLSOutcome(
                    f"{actual}:BF->{self._flipped(actual)}",
                    actual,
                    self._flipped(actual),
                    "bit_flip",
                    faults["bit_flip"],
                )
                for actual in ("g", "e")
            )
        if faults["phase_flip"] > 0.0:
            rows.extend(
                FockTLSOutcome(
                    f"{actual}:PF->{self._flipped(actual)}",
                    actual,
                    self._flipped(actual),
                    "phase_flip",
                    faults["phase_flip"],
                )
                for actual in ("g", "e")
            )
        return tuple(rows)

    def kraus(self, actual: str) -> np.ndarray:
        return tls_readout_kraus(
            int(self.cutoff),
            frequency=float(self.frequency),
            phase=float(self.phase),
            outcome=str(actual),
            quadrature=str(self.quadrature),
        )

    def feedback_unitary(self, outcome: FockTLSOutcome) -> np.ndarray:
        displacement = -float(self.feedback_gain) * outcome.reported_sign
        beta = displacement_beta_for_axis(axis=str(self.feedback_axis), displacement=displacement)
        return weyl_operator(int(self.cutoff), beta)

    def probabilities(self, rho: np.ndarray) -> np.ndarray:
        density = np.asarray(rho, dtype=complex)
        values: list[float] = []
        for outcome in self.outcomes():
            k = self.kraus(outcome.actual)
            base = float(np.real(np.trace(k @ density @ k.conjugate().T)))
            values.append(float(outcome.fault_probability) * max(base, 0.0))
        return np.asarray(values, dtype=float)

    def apply_conditioned(self, rho: np.ndarray, outcome: FockTLSOutcome) -> FockTLSResult:
        density = np.asarray(rho, dtype=complex)
        k = self.kraus(outcome.actual)
        raw = k @ density @ k.conjugate().T
        base_probability = float(np.real(np.trace(raw)))
        probability = float(outcome.fault_probability) * base_probability
        if probability <= 0.0 or not np.isfinite(probability):
            raise ValueError(f"cannot condition on zero-probability outcome {outcome.label!r}.")
        u = self.feedback_unitary(outcome)
        raw = u @ raw @ u.conjugate().T
        trace = float(np.real(np.trace(raw)))
        trace_error = abs(trace - base_probability)
        normalized = raw / trace
        normalized = 0.5 * (normalized + normalized.conjugate().T)
        return FockTLSResult(
            rho=normalized,
            outcome=outcome,
            probability=probability,
            base_probability=base_probability,
            trace_error=trace_error,
        )


__all__ = [
    "FaultyTLSFockStep",
    "FockTLSOutcome",
    "FockTLSResult",
    "annihilation_matrix",
    "characteristic",
    "characteristic_xpxp_hbar2",
    "displacement_beta_for_axis",
    "displacement_beta_for_axis_xpxp_hbar2",
    "finite_gkp_codeword",
    "ket_to_density",
    "q_squeezed_vacuum",
    "quadrature_matrix",
    "quadrature_matrix_xpxp_hbar2",
    "tls_readout_kraus",
    "weyl_operator",
    "weyl_operator_xpxp_hbar2",
]
