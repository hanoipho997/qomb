r"""Analytic and grid oracle for displaced-squeezed superpositions.

This module is a *referee* for the Bohnmann *et al.* reproduction (Phys. Rev. A
**111**, 022432 (2025); arXiv:2408.14251).  It deliberately shares no code with
the production path: it imports neither the paper module, nor
:class:`~qomb.hybrid.states.SparseThetaKet`, nor the native theta
contraction.  Agreement with the native backend is therefore evidence rather
than tautology.  Source constants are duplicated here on purpose.

Convention
----------
Everything in this module is expressed in the **paper's** convention

``[q,p]=i``, ``a=(q+ip)/sqrt(2)``,
``D_B(lambda)=exp[(lambda a^dag - lambda^* a)/sqrt(2)]=exp[-i Re(lambda) p + i Im(lambda) q]``,

so ``D_B(x+iy)`` shifts ``q`` by ``+x`` and boosts ``p`` by ``+y``.  Callers
holding repository-convention labels must convert at the boundary; this module
never sees a repository displacement.  The Weyl action used throughout is

``[D_B(x+iy) psi](q) = e^{i y (q - x/2)} psi(q - x)``.

The represented object is the unnormalized ensemble

``|psi> = sum_j coefficients[j] D_B(shifts[j]) S(r)|0>``,  ``r = -ln(Delta)``,

whose squeezed vacuum has ``<q^2> = Delta^2/2`` and ``<p^2> = 1/(2 Delta^2)``,
i.e. wavefunction ``psi_0(q) = (pi Delta^2)^{-1/4} exp(-q^2/(2 Delta^2))``.

Two independent routes are implemented and cross-checked against each other in
the tests:

* :meth:`DisplacedSqueezedEnsemble.weyl_matrix_element` -- a closed-form
  Gaussian overlap, exact up to floating point;
* :class:`GridWavefunction` -- position-grid quadrature that evaluates every
  displaced Gaussian analytically at the grid points (no interpolation) and
  integrates numerically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

#: Source stabilizers in paper coordinates: S_X shifts q, S_Z boosts p.
STABILIZER_SHIFT_PAPER: dict[str, complex] = {
    "X": 2.0 * math.sqrt(math.pi) + 0.0j,
    "Z": 2.0j * math.sqrt(math.pi),
}

#: Source logical operators in paper coordinates (half a stabilizer).
LOGICAL_SHIFT_PAPER: dict[str, complex] = {
    "X": math.sqrt(math.pi) + 0.0j,
    "Z": 1.0j * math.sqrt(math.pi),
}


def _validated_axis(axis: str) -> str:
    key = str(axis).upper()
    if key not in ("X", "Z"):
        raise ValueError(f"axis must be 'X' or 'Z', got {axis!r}.")
    return key


def effective_squeezing_from_expectation(expectation: complex) -> float:
    r"""Return ``Delta = sqrt(ln(1/|<S>|^2) / (2 pi))``.

    This is the source's effective-squeezing definition.  It depends only on
    ``|<S>|``, so it is well posed for a complex stabilizer expectation.
    """

    value = complex(expectation)
    magnitude = abs(value)
    if magnitude == 0.0:
        raise ZeroDivisionError(
            "stabilizer expectation vanished; the effective squeezing is infinite."
        )
    if magnitude > 1.0 + 1e-9:
        raise ValueError(
            f"|<S>|={magnitude:.12f} exceeds one; a unitary stabilizer cannot have "
            "an expectation of modulus greater than one in any physical state."
        )
    clipped = min(magnitude, 1.0)
    if clipped == 1.0:
        return 0.0
    return math.sqrt(-math.log(clipped**2) / (2.0 * math.pi))


@dataclass(frozen=True)
class DisplacedSqueezedEnsemble:
    """``sum_j coefficients[j] D_B(shifts[j]) S(-ln Delta)|0>`` in paper coordinates."""

    delta: float
    shifts: tuple[complex, ...]
    coefficients: tuple[complex, ...]

    def __post_init__(self) -> None:
        delta = float(self.delta)
        if not math.isfinite(delta) or delta <= 0.0:
            raise ValueError(f"delta must be positive and finite, got {self.delta!r}.")
        shifts = tuple(complex(value) for value in self.shifts)
        coefficients = tuple(complex(value) for value in self.coefficients)
        if not shifts or len(shifts) != len(coefficients):
            raise ValueError("shifts and coefficients must be non-empty and equal length.")
        for value in shifts + coefficients:
            if not (math.isfinite(value.real) and math.isfinite(value.imag)):
                raise ValueError("shifts and coefficients must be finite.")
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "shifts", shifts)
        object.__setattr__(self, "coefficients", coefficients)

    @property
    def squeezing_parameter(self) -> float:
        """Return ``r = -ln(Delta)``."""

        return -math.log(self.delta)

    def values(self, q: np.ndarray) -> np.ndarray:
        r"""Evaluate ``psi(q)`` exactly at arbitrary points.

        Each term is ``c_j e^{i y_j (q - x_j/2)} psi_0(q - x_j)`` with ``psi_0``
        the analytic squeezed Gaussian, so no interpolation is involved.
        """

        points = np.asarray(q, dtype=float)
        delta = self.delta
        prefactor = (math.pi * delta**2) ** -0.25
        total = np.zeros(points.shape, dtype=complex)
        for coefficient, shift in zip(self.coefficients, self.shifts):
            x = shift.real
            y = shift.imag
            gaussian = prefactor * np.exp(-((points - x) ** 2) / (2.0 * delta**2))
            total += coefficient * np.exp(1.0j * y * (points - x / 2.0)) * gaussian
        return total

    def weyl_matrix_element(self, lambda_paper: complex = 0.0) -> complex:
        r"""Return the unnormalized ``<psi| D_B(lambda) |psi>`` in closed form.

        For ``psi_a = D_B(mu_a) psi_0`` and ``lambda = x + iy`` the exact
        Gaussian integral is

        ``<psi_a|D_B(lambda)|psi_b> = e^{i Phi} e^{i k M} e^{-k^2 Delta^2/4}
        e^{-(A-B)^2/(4 Delta^2)}``

        with ``A = x_a``, ``B = x + x_b``, ``M = (A+B)/2``,
        ``k = y - y_a + y_b`` and
        ``Phi = y_a x_a/2 - y x/2 - y_b x - y_b x_b/2``.
        """

        lam = complex(lambda_paper)
        x, y = lam.real, lam.imag
        delta = self.delta
        total = 0.0 + 0.0j
        for bra_coefficient, bra_shift in zip(self.coefficients, self.shifts):
            x_a, y_a = bra_shift.real, bra_shift.imag
            for ket_coefficient, ket_shift in zip(self.coefficients, self.shifts):
                x_b, y_b = ket_shift.real, ket_shift.imag
                weight = np.conjugate(bra_coefficient) * ket_coefficient
                if weight == 0.0:
                    continue
                a_center = x_a
                b_center = x + x_b
                midpoint = 0.5 * (a_center + b_center)
                k = y - y_a + y_b
                phase = y_a * x_a / 2.0 - y * x / 2.0 - y_b * x - y_b * x_b / 2.0
                total += (
                    weight
                    * np.exp(1.0j * (phase + k * midpoint))
                    * np.exp(-(k**2) * delta**2 / 4.0)
                    * np.exp(-((a_center - b_center) ** 2) / (4.0 * delta**2))
                )
        return complex(total)

    def wigner(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        r"""Return the unnormalized Wigner function ``W(q,p)`` in closed form.

        Derived independently of the production theta/FFT path, by evaluating

        ``W(q,p) = (2 pi)^-1 Int dy psi*(q+y/2) psi(q-y/2) e^{i p y}``

        term by term.  With ``psi_j(u) = c_j e^{i y_j (u - x_j/2)} g(u - x_j)``
        and ``g`` the squeezed Gaussian, each ``(j,k)`` Gaussian integral closes
        exactly to

        ``W_jk = (1/pi) conj(c_j) c_k
        exp[i q (y_k - y_j) + i (x_k y_j - x_j y_k)/2 - i delta (p - Ybar)]
        exp[-(q - Xbar)^2 / Delta^2] exp[-Delta^2 (p - Ybar)^2]``

        with ``Xbar = (x_j + x_k)/2``, ``Ybar = (y_j + y_k)/2`` and
        ``delta = x_k - x_j``.

        The physics of Figure 2 lives entirely in the ``j != k`` terms: they sit
        midway between the lobes at ``Xbar`` and oscillate in ``p`` at frequency
        ``delta``.  Those oscillations integrate to
        ``exp(-delta^2/(4 Delta^2))`` over ``p``, which is why they are invisible
        in the ``q`` marginal yet dominate ``<S_X>``.

        ``Int W dq dp`` equals :meth:`norm_squared`, not one; divide by it (or
        call :meth:`normalized_wigner`) for the physical, integral-one array.
        """

        q_values = np.asarray(q, dtype=float)
        p_values = np.asarray(p, dtype=float)
        if q_values.shape != p_values.shape:
            raise ValueError(
                f"q and p must have the same shape, got {q_values.shape} and {p_values.shape}."
            )
        delta = self.delta
        total = np.zeros(q_values.shape, dtype=complex)
        for bra_coefficient, bra_shift in zip(self.coefficients, self.shifts):
            x_j, y_j = bra_shift.real, bra_shift.imag
            for ket_coefficient, ket_shift in zip(self.coefficients, self.shifts):
                x_k, y_k = ket_shift.real, ket_shift.imag
                weight = np.conjugate(bra_coefficient) * ket_coefficient
                if weight == 0.0:
                    continue
                x_bar = 0.5 * (x_j + x_k)
                y_bar = 0.5 * (y_j + y_k)
                offset = x_k - x_j
                phase = (
                    q_values * (y_k - y_j)
                    + 0.5 * (x_k * y_j - x_j * y_k)
                    - offset * (p_values - y_bar)
                )
                total += (
                    weight
                    / math.pi
                    * np.exp(1.0j * phase)
                    * np.exp(-((q_values - x_bar) ** 2) / delta**2)
                    * np.exp(-(delta**2) * (p_values - y_bar) ** 2)
                )
        return total

    def normalized_wigner(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Return the physical Wigner function, ``Int W dq dp = 1``."""

        norm = self.norm_squared()
        if norm <= 0.0:
            raise ZeroDivisionError("cannot normalize a zero-norm ensemble.")
        return self.wigner(q, p) / norm

    def norm_squared(self) -> float:
        """Return ``<psi|psi>`` (the cumulative success probability for an LCU state)."""

        value = self.weyl_matrix_element(0.0)
        if abs(value.imag) > 1e-12 * max(1.0, abs(value.real)):
            raise ArithmeticError(f"norm has a non-negligible imaginary residue {value.imag:.3e}.")
        return float(value.real)

    def expectation(self, lambda_paper: complex) -> complex:
        """Return the normalized ``<D_B(lambda)>``."""

        norm = self.norm_squared()
        if norm <= 0.0:
            raise ZeroDivisionError("cannot normalize a zero-norm ensemble.")
        return self.weyl_matrix_element(lambda_paper) / norm

    def wigner_repo(self, q: np.ndarray, p: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        r"""Return the Wigner function on canonical repository ``(q, p)`` points.

        The source and public repository coordinates now both use ``[q,p]=i``;
        this adapter changes only the displacement-label semantics elsewhere,
        not the physical Wigner axes or its normalization.
        """

        q_values = np.asarray(q, dtype=float)
        p_values = np.asarray(p, dtype=float)
        values = self.wigner(q_values, p_values)
        if normalize:
            norm = self.norm_squared()
            if norm <= 0.0:
                raise ZeroDivisionError("cannot normalize a zero-norm ensemble.")
            values = values / norm
        return values

    def stabilizer_expectation(self, axis: Literal["X", "Z"]) -> complex:
        """Return ``<S_X>`` or ``<S_Z>``."""

        return self.expectation(STABILIZER_SHIFT_PAPER[_validated_axis(axis)])

    def logical_expectation(self, axis: Literal["X", "Z"]) -> complex:
        """Return ``<X_L>`` or ``<Z_L>``."""

        return self.expectation(LOGICAL_SHIFT_PAPER[_validated_axis(axis)])

    def effective_squeezing(self, axis: Literal["X", "Z"]) -> float:
        """Return the source's effective squeezing along ``axis``."""

        return effective_squeezing_from_expectation(self.stabilizer_expectation(axis))


def squeezed_vacuum(delta: float) -> DisplacedSqueezedEnsemble:
    """Return the initial state ``S(-ln Delta)|0>`` of checkpoint ``(a)``."""

    return DisplacedSqueezedEnsemble(delta=delta, shifts=(0.0 + 0.0j,), coefficients=(1.0 + 0.0j,))


def lcu_state(rounds: int, delta: float) -> DisplacedSqueezedEnsemble:
    r"""Return the unnormalized ``K_0^n S(r)|0>`` of Figure 2.

    ``K_0 = [D_B(-sqrt(pi)) + D_B(+sqrt(pi))]/2`` and, because the two
    displacements are parallel real shifts that commute exactly,

    ``K_0^n = 2^{-n} sum_j C(n,j) D_B((n-2j) sqrt(pi))``.

    The returned coefficients are the exact unnormalized binomial weights, so a
    two-round state carries the ``1:2:1`` ratio directly.
    """

    n = int(rounds)
    if n < 0:
        raise ValueError("rounds must be nonnegative.")
    shifts = tuple((n - 2 * j) * math.sqrt(math.pi) + 0.0j for j in range(n + 1))
    coefficients = tuple(2.0**-n * math.comb(n, j) + 0.0j for j in range(n + 1))
    return DisplacedSqueezedEnsemble(delta=delta, shifts=shifts, coefficients=coefficients)


def cumulative_success_probability(rounds: int, delta: float) -> float:
    r"""Return the exact Gram-formula ``P_n``.

    ``P_n = 4^{-n} sum_{j,k} C(n,j) C(n,k) exp[-pi (j-k)^2 / Delta^2]``.

    Written out independently of :class:`DisplacedSqueezedEnsemble` so that the
    two closed forms check each other.
    """

    n = int(rounds)
    if n < 0:
        raise ValueError("rounds must be nonnegative.")
    d = float(delta)
    return float(
        4.0**-n
        * sum(
            math.comb(n, j) * math.comb(n, k) * math.exp(-math.pi * (j - k) ** 2 / d**2)
            for j in range(n + 1)
            for k in range(n + 1)
        )
    )


def stabilizer_ratio(rounds: int, delta: float) -> float:
    r"""Return the exact Gram-formula ``R_n = <S_X>``.

    ``R_n = 4^{-n} sum_{j,k} C(n,j) C(n,k) exp[-pi (1+j-k)^2/Delta^2] / P_n``.
    """

    n = int(rounds)
    if n < 0:
        raise ValueError("rounds must be nonnegative.")
    d = float(delta)
    numerator = (
        4.0**-n
        * sum(
            math.comb(n, j) * math.comb(n, k) * math.exp(-math.pi * (1 + j - k) ** 2 / d**2)
            for j in range(n + 1)
            for k in range(n + 1)
        )
    )
    return float(numerator / cumulative_success_probability(n, d))


def effective_squeezing_x(rounds: int, delta: float) -> float:
    """Return ``Delta_X`` after ``rounds`` accepted LCU rounds, from the Gram formula."""

    return effective_squeezing_from_expectation(stabilizer_ratio(rounds, delta))


@dataclass(frozen=True)
class EnsembleMixture:
    """An incoherent mixture ``rho = sum_k |psi_k><psi_k|`` of pure ensembles.

    Each member carries its own weight through its coefficients, so the mixture
    is unnormalized exactly as the members are.  Cross terms *between* members
    are absent by construction -- that is the whole point of the type, and it is
    what distinguishes a traced ancilla path (checkpoint ``(b)``) or a reset
    history from a coherent superposition.
    """

    members: tuple[DisplacedSqueezedEnsemble, ...]

    def __post_init__(self) -> None:
        members = tuple(self.members)
        if not members:
            raise ValueError("a mixture needs at least one member.")
        object.__setattr__(self, "members", members)

    def weyl_matrix_element(self, lambda_paper: complex = 0.0) -> complex:
        """Return the unnormalized ``Tr[rho D_B(lambda)]``."""

        return complex(
            sum(member.weyl_matrix_element(lambda_paper) for member in self.members)
        )

    def norm_squared(self) -> float:
        return float(sum(member.norm_squared() for member in self.members))

    def expectation(self, lambda_paper: complex) -> complex:
        norm = self.norm_squared()
        if norm <= 0.0:
            raise ZeroDivisionError("cannot normalize a zero-norm mixture.")
        return self.weyl_matrix_element(lambda_paper) / norm

    def stabilizer_expectation(self, axis: Literal["X", "Z"]) -> complex:
        return self.expectation(STABILIZER_SHIFT_PAPER[_validated_axis(axis)])

    def effective_squeezing(self, axis: Literal["X", "Z"]) -> float:
        return effective_squeezing_from_expectation(self.stabilizer_expectation(axis))

    def wigner(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Return the unnormalized mixture Wigner: members add, with no cross terms.

        The absent cross terms between members are the whole point: a traced
        ancilla path carries no interference, so its Wigner has no fringes.
        """

        return np.sum([member.wigner(q, p) for member in self.members], axis=0)

    def wigner_repo(self, q: np.ndarray, p: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        """Return the mixture Wigner on canonical repository ``(q, p)`` points."""

        q_values = np.asarray(q, dtype=float)
        p_values = np.asarray(p, dtype=float)
        values = self.wigner(q_values, p_values)
        if normalize:
            norm = self.norm_squared()
            if norm <= 0.0:
                raise ZeroDivisionError("cannot normalize a zero-norm mixture.")
            values = values / norm
        return values


def split_paths_mixture(delta: float) -> EnsembleMixture:
    r"""Return checkpoint ``(b)``: the traced two-path mixture of Figure 2.

    After ``H`` and the conditional split but *before* the closing Hadamard, the
    joint state is ``[|0> D_B(+sqrt(pi))|psi_0> + |1> D_B(-sqrt(pi))|psi_0>]/sqrt(2)``.
    Tracing the ancilla leaves the equal-weight *incoherent* mixture of the two
    displaced squeezed states, which still has ``Delta_X = 1/Delta`` because a
    real ``q`` shift commutes with ``S_X``.
    """

    weight = 1.0 / math.sqrt(2.0)
    return EnsembleMixture(
        tuple(
            DisplacedSqueezedEnsemble(
                delta=delta,
                shifts=(sign * math.sqrt(math.pi) + 0.0j,),
                coefficients=(weight + 0.0j,),
            )
            for sign in (+1.0, -1.0)
        )
    )


@dataclass(frozen=True)
class GridWavefunction:
    """Position-grid quadrature referee, independent of the closed forms.

    The ensemble is evaluated analytically at the grid points and the Weyl
    action is applied analytically too, so the only error is the trapezoidal
    quadrature of a Gaussian-decaying integrand, which converges spectrally.
    ``half_width`` and ``points`` are convergence knobs and must be swept, not
    trusted.
    """

    ensemble: DisplacedSqueezedEnsemble
    half_width: float = 40.0
    points: int = 400_001

    def __post_init__(self) -> None:
        half_width = float(self.half_width)
        points = int(self.points)
        if not math.isfinite(half_width) or half_width <= 0.0:
            raise ValueError("half_width must be positive and finite.")
        if points < 3:
            raise ValueError("points must be at least three.")
        object.__setattr__(self, "half_width", half_width)
        object.__setattr__(self, "points", points)

    @property
    def q(self) -> np.ndarray:
        return np.linspace(-self.half_width, self.half_width, self.points)

    def weyl_matrix_element(self, lambda_paper: complex = 0.0) -> complex:
        r"""Return ``<psi|D_B(lambda)|psi>`` by numerical quadrature."""

        lam = complex(lambda_paper)
        x, y = lam.real, lam.imag
        q = self.q
        bra = self.ensemble.values(q)
        # [D_B(x+iy) psi](q) = e^{i y (q - x/2)} psi(q - x), evaluated exactly.
        ket = np.exp(1.0j * y * (q - x / 2.0)) * self.ensemble.values(q - x)
        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        return complex(trapezoid(np.conjugate(bra) * ket, q))

    def norm_squared(self) -> float:
        value = self.weyl_matrix_element(0.0)
        return float(value.real)

    def expectation(self, lambda_paper: complex) -> complex:
        norm = self.norm_squared()
        if norm <= 0.0:
            raise ZeroDivisionError("cannot normalize a zero-norm grid state.")
        return self.weyl_matrix_element(lambda_paper) / norm

    def stabilizer_expectation(self, axis: Literal["X", "Z"]) -> complex:
        return self.expectation(STABILIZER_SHIFT_PAPER[_validated_axis(axis)])

    def effective_squeezing(self, axis: Literal["X", "Z"]) -> float:
        return effective_squeezing_from_expectation(self.stabilizer_expectation(axis))

    def convergence_report(self, lambda_paper: complex = 0.0) -> dict[str, Any]:
        """Return a self-convergence witness for the declared grid settings."""

        coarse = GridWavefunction(
            self.ensemble, half_width=self.half_width, points=(self.points - 1) // 2 + 1
        )
        narrow = GridWavefunction(
            self.ensemble, half_width=0.75 * self.half_width, points=self.points
        )
        reference = self.weyl_matrix_element(lambda_paper)
        return {
            "half_width": self.half_width,
            "points": self.points,
            "value": complex(reference),
            "halved_resolution_difference": float(
                abs(reference - coarse.weyl_matrix_element(lambda_paper))
            ),
            "narrowed_domain_difference": float(
                abs(reference - narrow.weyl_matrix_element(lambda_paper))
            ),
        }
