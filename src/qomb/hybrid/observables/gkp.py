r"""Effective GKP squeezing from the exact native characteristic.

The source definition (Bohnmann *et al.*, Phys. Rev. A **111**, 022432 (2025);
arXiv:2408.14251) is

``Delta_{X,Z} = sqrt( ln(1/|Tr(S_{X,Z} rho)|^2) / (2 pi) )``

evaluated on the *exact* stabilizer expectation.  This module never estimates a
width from a plot, a fitted Gaussian, or a marginal; it contracts the native
theta characteristic at the mapped stabilizer point and reports the convention
it used.

Convention boundary
-------------------
The paper uses ``[q,p]=i``, ``a=(q+ip)/sqrt(2)`` and its *physical*
displacement label
``D_B(lambda)=exp[-i Re(lambda) p + i Im(lambda) q]``.  The repository uses
the same quadratures but public oscillator constructors accept the ordinary
coherent label ``alpha`` of ``D(alpha)=exp(alpha a^dag-alpha^*a)``.  Thus

``D_B(lambda) = D(alpha=lambda/sqrt(2))``.

The repository characteristic is
``chi(beta)=Tr[rho exp(i(beta_q q + beta_p p))]`` and
``D(alpha)=exp[i sqrt(2) Im(alpha) q-i sqrt(2) Re(alpha) p]``, so the
canonical qqpp characteristic coordinate of a repository coherent label is

``(beta_q, beta_p) = sqrt(2) (Im alpha, -Re alpha)``.

Both steps are applied here once, at the boundary, and are locked by tests.  In
particular the source stabilizers map as

===================== ============================ ======================
Source                Repository coherent label    Characteristic beta_qqpp
===================== ============================ ======================
``S_X = D_B(2*sqrt(pi))``  ``D(sqrt(2*pi))``       ``(0, -2*sqrt(pi))``
``S_Z = D_B(2i*sqrt(pi))`` ``D(i*sqrt(2*pi))``     ``(2*sqrt(pi), 0)``
===================== ============================ ======================
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

#: The source stabilizers as paper-convention displacement labels.
STABILIZER_LABEL_PAPER: dict[str, complex] = {
    "X": 2.0 * math.sqrt(math.pi) + 0.0j,
    "Z": 2.0j * math.sqrt(math.pi),
}

#: The source logical operators as paper-convention displacement labels.
LOGICAL_LABEL_PAPER: dict[str, complex] = {
    "X": math.sqrt(math.pi) + 0.0j,
    "Z": 1.0j * math.sqrt(math.pi),
}


class _CharacteristicSource(Protocol):
    """Anything exposing the native single-mode characteristic contraction."""

    def characteristic(self, beta_qqpp: Sequence[float], *, normalize: bool = ...) -> complex: ...


def paper_to_repo_displacement(lambda_paper: complex) -> complex:
    r"""Return the repository coherent label of the source displacement ``D_B(lambda)``.

    ``D_B(lambda) = D_R(lambda/sqrt(2))``.  Every source displacement must be
    routed through this helper; passing a paper label such as ``sqrt(pi)``
    straight into a repository constructor is a convention error that silently
    changes the physics by a factor of ``sqrt(2)``.
    """

    value = complex(lambda_paper)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError("paper displacement label must be finite.")
    return value / math.sqrt(2.0)


def repo_to_paper_displacement(alpha_repo: complex) -> complex:
    """Return the source label of a repository displacement ``D_R(alpha)``."""

    value = complex(alpha_repo)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError("repository coherent label must be finite.")
    return value * math.sqrt(2.0)


def characteristic_beta(alpha_repo: complex) -> tuple[float, float]:
    r"""Return canonical ``(beta_q, beta_p)`` of coherent ``D(alpha)``.

    ``D(alpha)=exp[i sqrt(2) Im(alpha) q-i sqrt(2) Re(alpha) p]`` and the
    repository characteristic is ``chi(beta)=Tr[rho exp(i beta.T r))]``.
    """

    value = complex(alpha_repo)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError("repository coherent label must be finite.")
    return (float(math.sqrt(2.0) * value.imag), float(-math.sqrt(2.0) * value.real))


def _validated_axis(axis: str) -> str:
    key = str(axis).upper()
    if key not in ("X", "Z"):
        raise ValueError(f"axis must be 'X' or 'Z', got {axis!r}.")
    return key


def stabilizer_beta(axis: Literal["X", "Z"]) -> tuple[float, float]:
    """Return the characteristic coordinate of the source stabilizer ``S_axis``."""

    label = STABILIZER_LABEL_PAPER[_validated_axis(axis)]
    return characteristic_beta(paper_to_repo_displacement(label))


def logical_beta(axis: Literal["X", "Z"]) -> tuple[float, float]:
    """Return the characteristic coordinate of the source logical ``axis_L``."""

    label = LOGICAL_LABEL_PAPER[_validated_axis(axis)]
    return characteristic_beta(paper_to_repo_displacement(label))


@dataclass(frozen=True)
class GKPSqueezingResult:
    """An effective-squeezing measurement with its convention provenance."""

    axis: str
    delta: float
    expectation: complex
    beta_qqpp: tuple[float, float]
    paper_label: complex
    repo_label: complex

    @property
    def imaginary_residue(self) -> float:
        return float(abs(self.expectation.imag))

    def as_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "delta": self.delta,
            "expectation_real": float(self.expectation.real),
            "expectation_imag": float(self.expectation.imag),
            "expectation_abs": float(abs(self.expectation)),
            "imaginary_residue": self.imaginary_residue,
            "beta_qqpp": list(self.beta_qqpp),
            "paper_label": [float(self.paper_label.real), float(self.paper_label.imag)],
            "repo_label": [float(self.repo_label.real), float(self.repo_label.imag)],
            "source_convention": "[q,p]=i, a=(q+ip)/sqrt(2), D_B(lambda)",
            "repository_convention": "[q,p]=i, qqpp, a=(q+i p)/sqrt(2), D(alpha)=D_B(alpha*sqrt(2))",
        }


def delta_from_expectation(expectation: complex) -> float:
    r"""Return ``Delta = sqrt( ln(1/|<S>|^2) / (2 pi) )``.

    Depends only on ``|<S>|``, so it stays well posed when the expectation is
    complex.  ``|<S>| > 1`` is rejected: a unitary stabilizer cannot exceed
    modulus one in any physical state, so that indicates a broken contraction
    rather than a very bad code state.
    """

    value = complex(expectation)
    magnitude = abs(value)
    if magnitude == 0.0:
        raise ZeroDivisionError(
            "stabilizer expectation vanished; effective squeezing is infinite. "
            "For strongly squeezed inputs this can also mean the contraction "
            "underflowed, so check the characteristic before trusting it."
        )
    if magnitude > 1.0 + 1e-9:
        raise ValueError(
            f"|<S>|={magnitude:.12f} exceeds one, which is unphysical for a unitary "
            "stabilizer; the state or the contraction is wrong."
        )
    clipped = min(magnitude, 1.0)
    if clipped == 1.0:
        return 0.0
    return math.sqrt(-math.log(clipped**2) / (2.0 * math.pi))


def gkp_stabilizer_expectation(
    state: _CharacteristicSource,
    axis: Literal["X", "Z"],
) -> complex:
    """Return the exact native ``<S_axis>`` for a normalized single-mode state."""

    beta = stabilizer_beta(axis)
    return complex(state.characteristic(beta, normalize=True))


def gkp_logical_expectation(
    state: _CharacteristicSource,
    axis: Literal["X", "Z"],
) -> complex:
    """Return the exact native ``<axis_L>`` for a normalized single-mode state."""

    beta = logical_beta(axis)
    return complex(state.characteristic(beta, normalize=True))


def effective_gkp_squeezing(
    state: _CharacteristicSource,
    axis: Literal["X", "Z"],
    *,
    imaginary_tolerance: float | None = 1e-9,
) -> GKPSqueezingResult:
    r"""Return the source's effective GKP squeezing along ``axis``.

    ``state`` may be any object exposing the native single-mode
    ``characteristic(beta, normalize=True)`` contraction -- a
    :class:`~qomb.hybrid.states.SparseThetaKet` or an
    :class:`~qomb.hybrid.states.OscillatorThetaMixture`.

    ``imaginary_tolerance`` guards the physical expectation that an ideal GKP
    code state has a real stabilizer expectation.  Pass ``None`` to disable it
    for states where a complex expectation is legitimate (a phase-space-rotated
    or deliberately displaced code state).
    """

    key = _validated_axis(axis)
    paper_label = STABILIZER_LABEL_PAPER[key]
    repo_label = paper_to_repo_displacement(paper_label)
    beta = characteristic_beta(repo_label)
    expectation = complex(state.characteristic(beta, normalize=True))
    if imaginary_tolerance is not None:
        tolerance = float(imaginary_tolerance)
        if abs(expectation.imag) > tolerance:
            raise ArithmeticError(
                f"<S_{key}> has imaginary residue {expectation.imag:.3e} exceeding "
                f"{tolerance:.3e}; an ideal GKP stabilizer expectation is real. "
                "Pass imaginary_tolerance=None if a complex expectation is expected here."
            )
    return GKPSqueezingResult(
        axis=key,
        delta=delta_from_expectation(expectation),
        expectation=expectation,
        beta_qqpp=beta,
        paper_label=paper_label,
        repo_label=repo_label,
    )
