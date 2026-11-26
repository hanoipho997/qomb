"""Canonical operation constructors used by adapters and paper benchmarks.

Constructors in this module accept parameters in their *source* convention
(complex coherent labels ``alpha``, qubit rotation angles, beam-splitter
angles) and lower them exactly once into the canonical ``[q,p]=i``/``qqpp`` affine
Heisenberg data carried by :class:`~qomb.hybrid.ir.AffineGaussian`.

Convention lock for the coherent label ``alpha``
------------------------------------------------
The canonical GKPTheta convention is ``hbar=1``, i.e. ``[q,p]=i`` and
``a=(q+i p)/sqrt(2)``, which gives ``[a,a^dagger]=1``.  Therefore

``alpha a^dagger - alpha^* a = i sqrt(2) (Im(alpha) q - Re(alpha) p)``

so ``D(alpha)=exp(alpha a^dagger - alpha^* a)`` acts in the Heisenberg picture
as the pure translation

``q -> q + sqrt(2) Re(alpha)``,  ``p -> p + sqrt(2) Im(alpha)``.

A coherent state ``|alpha>`` is therefore centred at
``sqrt(2) (Re alpha, Im alpha)`` in canonical coordinates.  The coherent
label itself is convention-independent; only a raw real phase-space vector
needs an explicit adapter at a noncanonical boundary.
"""

from __future__ import annotations

import numpy as np

from ..conventions import qpqp_to_qqpp
from .ir import AffineGaussian, QubitUnitary, SourceRef, Wire, WireKind, ZControlledGaussian


def _coherent_displacement_qqpp(alpha: complex) -> np.ndarray:
    """Return canonical ``(dq, dp)`` translation induced by ``D(alpha)``."""

    value = complex(alpha)
    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        raise ValueError("coherent label alpha must be finite.")
    return np.sqrt(2.0) * np.array([value.real, value.imag], dtype=float)


def affine_gaussian(
    matrix: np.ndarray,
    displacement: np.ndarray,
    targets: tuple[Wire, ...],
    *,
    source: SourceRef | None = None,
) -> AffineGaussian:
    return AffineGaussian(
        matrix=matrix,
        displacement=displacement,
        targets=targets,
        source=source or SourceRef("canonical-affine"),
    )


def displacement(target: Wire, dx: float, dp: float, *, source: SourceRef | None = None) -> AffineGaussian:
    if target.kind is not WireKind.MODE:
        raise ValueError("displacement target must be a mode.")
    return AffineGaussian(
        np.eye(2),
        np.array([float(dx), float(dp)]),
        (target,),
        source=source or SourceRef("displacement"),
    )


def squeeze(target: Wire, r: float, *, source: SourceRef | None = None) -> AffineGaussian:
    if target.kind is not WireKind.MODE:
        raise ValueError("squeeze target must be a mode.")
    r = float(r)
    return AffineGaussian(
        np.diag([np.exp(-r), np.exp(r)]),
        np.zeros(2),
        (target,),
        source=source or SourceRef("squeeze"),
    )


def z_quadrature_coupling(
    control: Wire,
    target: Wire,
    *,
    quadrature: str,
    coefficient: float,
    source: SourceRef | None = None,
) -> ZControlledGaussian:
    r"""Return the canonical branches of ``exp(i coefficient * r * Z)``.

    The canonical commutator is ``[q,p]=i``.  Consequently a ``q`` generator
    shifts ``p`` by ``+coefficient*Z`` and a ``p`` generator shifts ``q`` by
    ``-coefficient*Z``.
    """

    if control.kind is not WireKind.QUBIT:
        raise ValueError("coupling control must be a qubit.")
    if target.kind is not WireKind.MODE:
        raise ValueError("coupling target must be a mode.")
    coefficient = float(coefficient)
    if quadrature == "q":
        plus_d = np.array([0.0, coefficient])
    elif quadrature == "p":
        plus_d = np.array([-coefficient, 0.0])
    else:
        raise ValueError("quadrature must be 'q' or 'p'.")
    source = source or SourceRef("z-quadrature-coupling", detail=f"exp(i*{coefficient}*{quadrature}*Z)")
    plus = AffineGaussian(np.eye(2), plus_d, (target,), source=source)
    minus = AffineGaussian(np.eye(2), -plus_d, (target,), source=source)
    return ZControlledGaussian((control,), plus, minus, source=source)


def computational_conditional_displacement(
    control: Wire,
    target: Wire,
    alpha0: complex,
    alpha1: complex,
    *,
    source: SourceRef | None = None,
) -> ZControlledGaussian:
    r"""Return ``Dc(alpha0, alpha1) = |0><0| D(alpha0) + |1><1| D(alpha1)``.

    The branch selector is the computational value of ``control``: ``|0>`` has
    product-``Z`` eigenvalue ``+1`` and receives ``D(alpha0)``, while ``|1>``
    has eigenvalue ``-1`` and receives ``D(alpha1)``.  The branches are
    independent, so this constructor covers the asymmetric case that
    :func:`z_conditioned_displacement` specialises.
    """

    if control.kind is not WireKind.QUBIT:
        raise ValueError("conditional-displacement control must be a qubit.")
    if target.kind is not WireKind.MODE:
        raise ValueError("conditional-displacement target must be a mode.")
    source = source or SourceRef(
        "computational-conditional-displacement",
        detail=f"|0><0| D({alpha0}) + |1><1| D({alpha1})",
    )
    plus = AffineGaussian(np.eye(2), _coherent_displacement_qqpp(alpha0), (target,), source=source)
    minus = AffineGaussian(np.eye(2), _coherent_displacement_qqpp(alpha1), (target,), source=source)
    return ZControlledGaussian((control,), plus, minus, source=source)


def z_conditioned_displacement(
    control: Wire,
    target: Wire,
    alpha: complex,
    *,
    source: SourceRef | None = None,
) -> ZControlledGaussian:
    r"""Return the symmetric conditional displacement ``CD(alpha)``.

    ``CD(alpha) = exp[Z (alpha a^dagger - alpha^* a)] = Dc(+alpha, -alpha)``,
    i.e. ``|0>`` is displaced to ``+alpha`` and ``|1>`` to ``-alpha``.  This is
    the Liu *et al.* phase-space ISA conditional displacement; ``alpha`` is a
    coherent label in the source convention, not a canonical translation.

    The name records product-``Z`` generator conditioning.  It is deliberately
    distinct from Boolean control-on-``|1>`` semantics.
    """

    value = complex(alpha)
    source = source or SourceRef(
        "z-conditioned-displacement",
        detail=f"CD({value}) = exp[Z ({value} a^dag - conj({value}) a)]",
    )
    return computational_conditional_displacement(control, target, value, -value, source=source)


def qubit_rotation(
    target: Wire,
    theta: float,
    phi: float = 0.0,
    *,
    source: SourceRef | None = None,
) -> QubitUnitary:
    r"""Return the equatorial-axis qubit rotation ``R_phi(theta)``.

    Source-locked to Liu *et al.*, arXiv:2407.10381v3, Table A.1 and
    Eq. ``rot`` (rendered as Eq. (G1) in the v3 source):

    ``R_phi(theta) = exp[-i (theta/2) (cos(phi) X + sin(phi) Y)]``

    which in the computational basis is

    ``[[cos(theta/2), -i sin(theta/2) e^{-i phi}],
       [-i sin(theta/2) e^{+i phi}, cos(theta/2)]]``.

    The half-angle appears because ``theta`` is a Bloch-sphere rotation angle:
    ``R_0(pi)`` is ``-iX`` rather than ``X``.
    """

    if target.kind is not WireKind.QUBIT:
        raise ValueError("qubit rotation target must be a qubit.")
    theta_value = float(theta)
    phi_value = float(phi)
    if not np.isfinite(theta_value) or not np.isfinite(phi_value):
        raise ValueError("qubit rotation angles must be finite.")
    half = 0.5 * theta_value
    cos = np.cos(half)
    sin = np.sin(half)
    matrix = np.array(
        [
            [cos, -1.0j * sin * np.exp(-1.0j * phi_value)],
            [-1.0j * sin * np.exp(1.0j * phi_value), cos],
        ],
        dtype=complex,
    )
    return QubitUnitary(
        matrix,
        (target,),
        source=source
        or SourceRef(
            "qubit-rotation",
            detail=(
                "Liu et al. Table A.1 / Eq. rot: "
                f"R_phi(theta={theta_value}, phi={phi_value})"
            ),
            version="arXiv:2407.10381v3",
        ),
    )


def hadamard(target: Wire, *, source: SourceRef | None = None) -> QubitUnitary:
    """Return the exact Hadamard gate on ``target``."""

    if target.kind is not WireKind.QUBIT:
        raise ValueError("hadamard target must be a qubit.")
    matrix = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
    return QubitUnitary(matrix, (target,), source=source or SourceRef("hadamard"))


def beamsplitter(
    mode_a: Wire,
    mode_b: Wire,
    theta: float,
    phi: float = 0.0,
    *,
    source: SourceRef | None = None,
) -> AffineGaussian:
    r"""Return the two-mode beam splitter ``BS(theta, phi)``.

    Source-locked to Liu *et al.*, arXiv:2407.10381v3, Box IV.4 and
    Eqs. ``eq:BSgateunitary``, ``eq:athetaphi``, and ``eq:bthetaphi``
    (published as Eqs. (169)-(171)):

    ``BS(theta, phi) = exp[-i (theta/2) (e^{i phi} a^dagger b + e^{-i phi} a b^dagger)]``

    whose Heisenberg action on the annihilation operators is

    ``a -> a cos(theta/2) - i e^{+i phi} b sin(theta/2)``
    ``b -> b cos(theta/2) - i e^{-i phi} a sin(theta/2)``.

    ``theta=pi/2`` is balanced.  At ``theta=pi, phi=0`` the source gives a
    state swap accompanied by ``exp[-i pi (n_a+n_b)/2]``; it is not a bare
    phase-free ``SWAP``.  Wire order is load-bearing: ``mode_a`` is the ``a``
    operator and ``mode_b`` is ``b``, and swapping them is equivalent to
    ``phi -> -phi``.

    With ``phi=pi/2`` this reduces to the repository's real orthogonal mixing
    ``qomb.gates.beamsplitter`` at half the angle; that identity is
    locked by a test.
    """

    if mode_a.kind is not WireKind.MODE or mode_b.kind is not WireKind.MODE:
        raise ValueError("beamsplitter targets must be modes.")
    if mode_a == mode_b:
        raise ValueError("beamsplitter modes must be distinct.")
    theta_value = float(theta)
    phi_value = float(phi)
    if not np.isfinite(theta_value) or not np.isfinite(phi_value):
        raise ValueError("beamsplitter angles must be finite.")
    c = float(np.cos(0.5 * theta_value))
    s = float(np.sin(0.5 * theta_value))
    cp = float(np.cos(phi_value))
    sp = float(np.sin(phi_value))
    # Derive the compact historical interleaved block first, then convert it
    # explicitly to the IR's local qqpp order (q_a, q_b, p_a, p_b).
    matrix_xpxp = np.array(
        [
            [c, 0.0, s * sp, s * cp],
            [0.0, c, -s * cp, s * sp],
            [-s * sp, s * cp, c, 0.0],
            [-s * cp, -s * sp, 0.0, c],
        ],
        dtype=float,
    )
    matrix = qpqp_to_qqpp(matrix_xpxp)
    return AffineGaussian(
        matrix,
        np.zeros(4),
        (mode_a, mode_b),
        source=source
        or SourceRef(
            "beamsplitter",
            detail=(
                "Liu et al. Box IV.4 / Eqs. eq:BSgateunitary, eq:athetaphi, "
                f"eq:bthetaphi: BS(theta={theta_value}, phi={phi_value})"
            ),
            version="arXiv:2407.10381v3",
        ),
    )
