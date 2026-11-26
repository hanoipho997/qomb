#!/usr/bin/env python3
"""Batched ket-only theta amplitude oracle and one-dimensional rejection sampler.

Pure-state representation:

    |psi> = sum_{K in box} exp(g(K)) D(a + Xi K) |G_0(V)>
    g(K)  = c + ell^T K + K^T Q K          (complex; K in Z^S)

Conventions: qqpp, [q,p] = i hbar, hbar = 1, D(lam) = exp((i/hbar)(J lam)^T r).

The descriptor is deliberately *not* polymorphic in a raw ndarray's layout.
Every stored/public phase-space array is canonical ``qqpp`` (all ``q``
coordinates followed by all ``p`` coordinates) at ``hbar=1``.  Historical
interleaved ``xpxp``/``hbar=2`` data crosses this module only through the
explicit ``*_xpxp_hbar2`` import/export adapters on :class:`PureCombState`.

Amplitude contract (everything up to ONE global K-independent constant,
consistent across calls for a fixed descriptor — rejection only uses ratios):

    <x| D(lam) |G_0> = exp( -(i/2 hbar) lam_p^T lam_q
                            + (i/hbar) lam_p^T x ) * psi_0(x - lam_q)
    psi_0(y)         = exp( -(1/2) y^T W y )
    W                = (1/2) Vqq^{-1} - (i/hbar) sym(Vqq^{-1} Vqp)

(W validated for 1 mode against <qp+pq>/2 = c; purity check below.)

Closure updates implemented: apply_symplectic, apply_displacement (with the
Weyl phase -(i/2 hbar) omega(delta, Xi K) absorbed into ell), append_factor,
pin_outcome (exact homodyne conditioning by coordinate pinning — descriptor
shrink/Schur deletion is a later optimization).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from qomb.conventions import (
    HBAR,
    p_index,
    p_indices,
    q_index,
    q_indices,
    qpqp_to_qqpp,
    qqpp_to_qpqp,
    rescale_coordinate,
    rescale_covariance,
    rescale_generator,
    symplectic_form,
)

LEGACY_XPXP_HBAR = 2.0
"""Historical native-descriptor convention, available only through adapters."""


def _j_matrix(n_modes: int) -> np.ndarray:
    """Return the canonical qqpp symplectic form ``[[0,I],[-I,0]]``."""

    return symplectic_form(int(n_modes))


def _legacy_xpxp_hbar2_coordinate_to_qqpp(values: np.ndarray) -> np.ndarray:
    """Convert a historical physical coordinate/vector bank to canonical data."""

    return qpqp_to_qqpp(
        rescale_coordinate(
            np.asarray(values), hbar_from=LEGACY_XPXP_HBAR, hbar_to=HBAR
        )
    )


def _qqpp_coordinate_to_legacy_xpxp_hbar2(values: np.ndarray) -> np.ndarray:
    """Convert canonical physical coordinates to the explicit legacy boundary."""

    return rescale_coordinate(
        qqpp_to_qpqp(np.asarray(values)), hbar_from=HBAR, hbar_to=LEGACY_XPXP_HBAR
    )


def _legacy_xpxp_hbar2_covariance_to_qqpp(values: np.ndarray) -> np.ndarray:
    """Convert a historical covariance to canonical qqpp/hbar=1 data."""

    return qpqp_to_qqpp(
        rescale_covariance(
            np.asarray(values), hbar_from=LEGACY_XPXP_HBAR, hbar_to=HBAR
        )
    )


def _qqpp_covariance_to_legacy_xpxp_hbar2(values: np.ndarray) -> np.ndarray:
    """Convert a canonical covariance to the explicit legacy boundary."""

    return rescale_covariance(
        qqpp_to_qpqp(np.asarray(values)), hbar_from=HBAR, hbar_to=LEGACY_XPXP_HBAR
    )


def beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2: np.ndarray) -> np.ndarray:
    """Explicitly import a legacy Weyl-generator vector.

    Coordinate and generator scales are inverse.  This is intentionally a
    named adapter instead of an overloaded characteristic-function argument so
    a bare legacy array cannot be mistaken for canonical qqpp data.
    """

    return qpqp_to_qqpp(
        rescale_generator(
            np.asarray(beta_xpxp_hbar2), hbar_from=LEGACY_XPXP_HBAR, hbar_to=HBAR
        )
    )


def beta_qqpp_to_xpxp_hbar2(beta_qqpp: np.ndarray) -> np.ndarray:
    """Explicitly export a canonical Weyl-generator vector to legacy data."""

    return rescale_generator(
        qqpp_to_qpqp(np.asarray(beta_qqpp)), hbar_from=HBAR, hbar_to=LEGACY_XPXP_HBAR
    )


def _append_mode_embedding(num_modes: int) -> np.ndarray:
    """Return canonical indices embedding an ``N``-mode state into ``N+1`` modes."""

    n = int(num_modes)
    return np.concatenate((q_indices(n), (n + 1) + np.arange(n, dtype=int)))


def _beamsplitter_qqpp(num_modes: int, mode_a: int, mode_b: int, angle: float) -> np.ndarray:
    """Small local qqpp beam-splitter helper used only by script smoke tests."""

    n = int(num_modes)
    a = int(mode_a)
    b = int(mode_b)
    if not (0 <= a < n and 0 <= b < n and a != b):
        raise ValueError("beam-splitter modes must be distinct valid modes.")
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    out = np.eye(2 * n)
    for first, second in ((q_index(a, n), q_index(b, n)), (p_index(a, n), p_index(b, n))):
        out[np.ix_((first, second), (first, second))] = np.array(
            [[cosine, sine], [-sine, cosine]], dtype=float
        )
    return out


def _logsumexp_complex(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """log sum exp for complex exponents, stable via real-part shift."""
    shift = np.max(z.real, axis=axis, keepdims=True)
    return np.squeeze(shift, axis=axis) + np.log(np.sum(np.exp(z - shift), axis=axis))


def _logsumexp_complex_flat(z: np.ndarray) -> complex:
    z = np.asarray(z, dtype=complex)
    if z.size == 0:
        return -np.inf + 0.0j
    shift = float(np.max(z.real))
    total = np.sum(np.exp(z - shift))
    if total == 0:
        return -np.inf + 0.0j
    return shift + np.log(abs(total)) + 1j * np.angle(total)


def _logsumexp_real_flat(z: np.ndarray) -> float:
    z = np.asarray(z, dtype=float)
    if z.size == 0:
        return -np.inf
    shift = float(np.max(z))
    return shift + float(np.log(np.sum(np.exp(z - shift))))


@dataclass
class PureCombState:
    """Pure ket-only GKPTheta descriptor in canonical ``hbar=1``/``qqpp``.

    All arrays own their data.  Raw arrays have no self-describing layout, so
    the constructor accepts *only* the public canonical representation.  Use
    :meth:`from_xpxp_hbar2` or :meth:`to_xpxp_hbar2` at a historical boundary.
    """

    a: np.ndarray                 # (2N,) real
    Xi: np.ndarray                # (2N, S) real lattice embedding
    V: np.ndarray                 # (2N, 2N) real, PURE Gaussian Wigner cov
    c: complex
    ell: np.ndarray               # (S,) complex
    Q: np.ndarray                 # (S, S) complex symmetric
    kmax: tuple[int, ...]         # per-label box: K_j in [-kmax_j, kmax_j]
    pins: dict[int, float] = field(default_factory=dict)  # mode -> pinned q value
    hbar: float = HBAR
    _w_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate and detach canonical descriptor data.

        The hbar check is intentionally fail-closed.  Accepting a numerical
        ``hbar=2`` value here would let an old interleaved descriptor masquerade
        as public data with no way to recover its ordering.
        """

        hbar = float(self.hbar)
        if not np.isclose(hbar, HBAR, atol=1e-14, rtol=0.0):
            raise ValueError(
                "PureCombState stores only canonical hbar=1 qqpp data; use "
                "PureCombState.from_xpxp_hbar2(...) for historical descriptors."
            )
        a = np.array(self.a, dtype=float, copy=True)
        if a.ndim != 1 or a.size % 2:
            raise ValueError(f"a must be an even-length phase-space vector, got {a.shape}.")
        n = a.size // 2
        xi = np.array(self.Xi, dtype=float, copy=True)
        if xi.ndim != 2 or xi.shape[0] != 2 * n:
            raise ValueError(f"Xi must have shape ({2 * n}, S), got {xi.shape}.")
        labels = xi.shape[1]
        covariance = np.array(self.V, dtype=float, copy=True)
        if covariance.shape != (2 * n, 2 * n):
            raise ValueError(
                f"V must have shape {(2 * n, 2 * n)}, got {covariance.shape}."
            )
        ell = np.array(self.ell, dtype=complex, copy=True)
        quadratic = np.array(self.Q, dtype=complex, copy=True)
        if ell.shape != (labels,):
            raise ValueError(f"ell must have shape ({labels},), got {ell.shape}.")
        if quadratic.shape != (labels, labels):
            raise ValueError(
                f"Q must have shape ({labels}, {labels}), got {quadratic.shape}."
            )
        kmax = tuple(int(value) for value in self.kmax)
        if len(kmax) != labels or any(value < 0 for value in kmax):
            raise ValueError("kmax must contain one nonnegative bound per Xi column.")
        pins = {int(mode): float(value) for mode, value in self.pins.items()}
        if any(mode < 0 or mode >= n for mode in pins):
            raise ValueError("pin mode lies outside the descriptor.")
        if not (
            np.all(np.isfinite(a))
            and np.all(np.isfinite(xi))
            and np.all(np.isfinite(covariance))
            and np.all(np.isfinite(ell))
            and np.all(np.isfinite(quadratic))
            and all(np.isfinite(value) for value in pins.values())
        ):
            raise ValueError("PureCombState data must be finite.")
        if not np.allclose(covariance, covariance.T, atol=1e-12, rtol=0.0):
            raise ValueError("V must be symmetric.")
        if not np.allclose(quadratic, quadratic.T, atol=1e-12, rtol=0.0):
            raise ValueError("Q must be symmetric.")
        self.a = a
        self.Xi = xi
        self.V = covariance
        self.c = complex(self.c)
        self.ell = ell
        self.Q = quadratic
        self.kmax = kmax
        self.pins = pins
        self.hbar = HBAR

    @classmethod
    def from_xpxp_hbar2(
        cls,
        *,
        a_xpxp: np.ndarray,
        Xi_xpxp: np.ndarray,
        V_xpxp: np.ndarray,
        c: complex,
        ell: np.ndarray,
        Q: np.ndarray,
        kmax: tuple[int, ...] | list[int],
        pins: dict[int, float] | None = None,
    ) -> PureCombState:
        """Import an explicit historical interleaved ``hbar=2`` descriptor.

        Coefficients indexed by lattice labels are dimensionless and are left
        untouched; physical coordinates, covariance, and pin values are
        rescaled and permuted exactly once at this boundary.
        """

        return cls(
            a=_legacy_xpxp_hbar2_coordinate_to_qqpp(a_xpxp),
            # Xi has phase-space coordinates along axis 0, unlike a bank of
            # row vectors; transpose through the shared vector helper.
            Xi=_legacy_xpxp_hbar2_coordinate_to_qqpp(np.asarray(Xi_xpxp).T).T,
            V=_legacy_xpxp_hbar2_covariance_to_qqpp(V_xpxp),
            c=complex(c),
            ell=np.asarray(ell, dtype=complex),
            Q=np.asarray(Q, dtype=complex),
            kmax=tuple(int(value) for value in kmax),
            pins={
                int(mode): float(
                    rescale_coordinate(
                        value, hbar_from=LEGACY_XPXP_HBAR, hbar_to=HBAR
                    )
                )
                for mode, value in (pins or {}).items()
            },
        )

    def to_xpxp_hbar2(self) -> dict[str, object]:
        """Export this descriptor through the explicit historical adapter.

        The return mapping is deliberately named by legacy fields, making it
        unsuitable for accidental reuse as a canonical descriptor constructor.
        """

        return {
            "a_xpxp": _qqpp_coordinate_to_legacy_xpxp_hbar2(self.a),
            "Xi_xpxp": _qqpp_coordinate_to_legacy_xpxp_hbar2(self.Xi.T).T,
            "V_xpxp": _qqpp_covariance_to_legacy_xpxp_hbar2(self.V),
            "c": complex(self.c),
            "ell": self.ell.copy(),
            "Q": self.Q.copy(),
            "kmax": tuple(self.kmax),
            "pins": {
                int(mode): float(
                    rescale_coordinate(value, hbar_from=HBAR, hbar_to=LEGACY_XPXP_HBAR)
                )
                for mode, value in self.pins.items()
            },
            "hbar": LEGACY_XPXP_HBAR,
            "ordering": "xpxp",
        }

    # ----- constructors ----------------------------------------------------

    @classmethod
    def vacuum_like(cls, n_modes: int, vq: np.ndarray) -> PureCombState:
        """Product of squeezed cores, no comb labels yet."""
        n_modes = int(n_modes)
        variances = np.asarray(vq, dtype=float)
        if variances.shape != (n_modes,):
            raise ValueError(f"vq must have shape ({n_modes},), got {variances.shape}.")
        if np.any(variances <= 0.0) or not np.all(np.isfinite(variances)):
            raise ValueError("vq must contain positive finite variances.")
        V = np.zeros((2 * n_modes, 2 * n_modes))
        for j, v in enumerate(np.atleast_1d(vq)):
            V[q_index(j, n_modes), q_index(j, n_modes)] = v
            V[p_index(j, n_modes), p_index(j, n_modes)] = HBAR ** 2 / (4.0 * v)
        return cls(a=np.zeros(2 * n_modes), Xi=np.zeros((2 * n_modes, 0)), V=V,
                   c=0.0 + 0.0j, ell=np.zeros(0, complex), Q=np.zeros((0, 0), complex),
                   kmax=())

    @classmethod
    def fock_damped_qunaught(
        cls,
        beta: float,
        *,
        kmax: int,
        spacing: float | None = None,
        offset: float = 0.0,
        quadrature: str = "q",
    ) -> PureCombState:
        """One-mode Fock-damped ideal qunaught comb from the Mehler kernel.

        This constructs ``exp(-beta n_hat) sum_k |q = offset + spacing*k>``
        (or its Fourier-rotated p-comb) in the public ``hbar = 1`` convention.
        For ``s = exp(-beta)``, Mehler's kernel maps an ideal q-peak at ``x``
        to an unnormalised Gaussian

            exp[-x^2 tanh(beta)/(2 hbar)]
            exp[-(q - x/cosh(beta))^2/(2 hbar tanh(beta))].

        ``PureCombState.V`` stores the physical q variance, so the Gaussian
        q-comb core has ``Vqq = hbar*tanh(beta)/2``.  ``quadrature="p"``
        applies a -pi/2 phase-space rotation to the q-comb.
        """
        beta = float(beta)
        if not np.isfinite(beta) or beta <= 0.0:
            raise ValueError("beta must be positive and finite.")
        kmax = int(kmax)
        if kmax < 0:
            raise ValueError("kmax must be nonnegative.")
        spacing = float(np.sqrt(2.0 * np.pi * HBAR) if spacing is None else spacing)
        offset = float(offset)
        tanh_beta = float(np.tanh(beta))
        cosh_beta = float(np.cosh(beta))
        vq_core = 0.5 * HBAR * tanh_beta

        state = cls.vacuum_like(1, np.array([vq_core], dtype=float))
        state.a[q_index(0, 1)] = offset / cosh_beta
        state.Xi = np.array([[spacing / cosh_beta], [0.0]], dtype=float)
        state.c = -offset * offset * tanh_beta / (2.0 * HBAR)
        state.ell = np.array([-offset * spacing * tanh_beta / HBAR], dtype=complex)
        state.Q = np.array([[-spacing * spacing * tanh_beta / (2.0 * HBAR)]], dtype=complex)
        state.kmax = (kmax,)
        quadrature = str(quadrature).lower()
        if quadrature in {"q", "x"}:
            return state
        if quadrature in {"p", "momentum"}:
            rot = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=float)
            state.apply_symplectic(rot)
            return state
        raise ValueError("quadrature must be 'q' or 'p'.")

    def append_comb_factor(self, mode_xi: np.ndarray, kappa_env: float,
                           kmax: int, vq_core: float) -> PureCombState:
        """Tensor one fresh mode carrying a comb along mode_xi (2-vector).

        Envelope: g += -(kappa_env * |mode_xi|)^2 k^2 / 2  (V1-validated form
        for |mode_xi| = sqrt(2 pi hbar), the qunaught spacing).
        """
        n_modes = len(self.a) // 2
        twoN = len(self.a)
        S = self.Xi.shape[1]
        mode_xi = np.asarray(mode_xi, dtype=float)
        if mode_xi.shape != (2,) or not np.all(np.isfinite(mode_xi)):
            raise ValueError("mode_xi must be a finite canonical qqpp (q, p) pair.")
        new_modes = n_modes + 1
        old_to_new = _append_mode_embedding(n_modes)
        a = np.zeros(2 * new_modes, dtype=float)
        a[old_to_new] = self.a
        Xi = np.zeros((twoN + 2, S + 1))
        Xi[old_to_new, :S] = self.Xi
        Xi[q_index(n_modes, new_modes), S] = mode_xi[0]
        Xi[p_index(n_modes, new_modes), S] = mode_xi[1]
        V = np.zeros((twoN + 2, twoN + 2))
        V[np.ix_(old_to_new, old_to_new)] = self.V
        V[q_index(n_modes, new_modes), q_index(n_modes, new_modes)] = vq_core
        V[p_index(n_modes, new_modes), p_index(n_modes, new_modes)] = HBAR ** 2 / (4.0 * vq_core)
        ell = np.concatenate([self.ell, [0.0 + 0.0j]])
        Q = np.zeros((S + 1, S + 1), complex)
        Q[:S, :S] = self.Q
        Q[S, S] = -0.5 * (kappa_env * float(np.linalg.norm(mode_xi))) ** 2
        return replace(self, a=a, Xi=Xi, V=V, ell=ell, Q=Q,
                       kmax=self.kmax + (int(kmax),))

    def append_gaussian_mode(self, vq_core: float) -> PureCombState:
        """Tensor one fresh pure Gaussian mode with q variance ``vq_core``.

        This is the environment-mode primitive used by Gaussian-noise
        dilations.  It adds no lattice label; the global descriptor remains a
        pure ket object.
        """
        n_modes = len(self.a) // 2
        twoN = len(self.a)
        vq = float(vq_core)
        if not np.isfinite(vq) or vq <= 0:
            raise ValueError("vq_core must be positive and finite.")
        new_modes = n_modes + 1
        old_to_new = _append_mode_embedding(n_modes)
        a = np.zeros(2 * new_modes, dtype=float)
        a[old_to_new] = self.a
        Xi = np.zeros((twoN + 2, self.Xi.shape[1]))
        Xi[old_to_new, :] = self.Xi
        V = np.zeros((twoN + 2, twoN + 2))
        V[np.ix_(old_to_new, old_to_new)] = self.V
        V[q_index(n_modes, new_modes), q_index(n_modes, new_modes)] = vq
        V[p_index(n_modes, new_modes), p_index(n_modes, new_modes)] = HBAR ** 2 / (4.0 * vq)
        return replace(self, a=a, Xi=Xi, V=V)

    # ----- closure updates --------------------------------------------------

    def apply_symplectic(self, Smat: np.ndarray) -> None:
        J = _j_matrix(len(self.a) // 2)
        Smat = np.asarray(Smat, dtype=float)
        if Smat.shape != self.V.shape:
            raise ValueError(f"symplectic matrix must have shape {self.V.shape}, got {Smat.shape}.")
        if not np.allclose(Smat.T @ J @ Smat, J, atol=1e-10):
            raise ValueError("matrix is not symplectic in canonical qqpp ordering.")
        self.a = Smat @ self.a
        self.Xi = Smat @ self.Xi
        self.V = Smat @ self.V @ Smat.T
        self._w_cache = None

    def apply_displacement(self, delta: np.ndarray) -> None:
        """D(delta) D(a + Xi K) = e^{-(i/2hbar) omega(delta, a + Xi K)} D(...)."""
        delta = np.asarray(delta, dtype=float)
        if delta.shape != self.a.shape or not np.all(np.isfinite(delta)):
            raise ValueError(f"delta must be a finite canonical qqpp vector of shape {self.a.shape}.")
        J = _j_matrix(len(self.a) // 2)
        self.ell = self.ell - 0.5j / self.hbar * (self.Xi.T @ J.T @ delta)
        self.c = self.c - 0.5j / self.hbar * float(delta @ J @ self.a)
        self.a = self.a + delta

    def pin_outcome(self, mode: int, value: float) -> None:
        """Exact homodyne conditioning: evaluate the wavefunction at q_mode =
        value from now on. Correct because conditioning a pure state on a
        position-basis outcome IS partial evaluation of the wavefunction.
        (Descriptor shrink via Schur on W = optimization, not needed for
        correctness; memory cost is one pinned coordinate.)"""
        assert mode not in self.pins
        self.pins = dict(self.pins)
        self.pins[mode] = float(value)

    # ----- amplitude oracle --------------------------------------------------

    def _w_matrix(self) -> np.ndarray:
        if self._w_cache is not None:
            return self._w_cache
        n = len(self.a) // 2
        qi = q_indices(n)
        pi = p_indices(n)
        Vqq = self.V[np.ix_(qi, qi)]
        Vqp = self.V[np.ix_(qi, pi)]
        # purity: (2 V J / hbar)^2 = -I
        VJ = 2.0 * self.V @ _j_matrix(n) / self.hbar
        assert np.allclose(VJ @ VJ, -np.eye(2 * n), atol=1e-8), "V not pure"
        Vqq_inv = np.linalg.inv(Vqq)
        M = Vqq_inv @ Vqp
        W = 0.5 * Vqq_inv - 1j / self.hbar * 0.5 * (M + M.T)
        assert np.allclose(W, W.T, atol=1e-9)
        W.setflags(write=False)
        self._w_cache = W
        return W

    def _k_grid(self) -> np.ndarray:
        if not self.kmax:
            return np.zeros((1, 0), dtype=float)
        grids = np.meshgrid(*[np.arange(-k, k + 1) for k in self.kmax], indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=1).astype(float)  # (T, S)

    def log_amplitude(self, Xq: np.ndarray) -> np.ndarray:
        """log <x|psi> (up to global const) for batched FULL q-vectors.

        Xq: (B, N) — pinned coordinates in Xq are overwritten by stored pins.
        Returns (B,) complex log amplitudes.
        """
        n = len(self.a) // 2
        Xq = np.array(np.atleast_2d(Xq), float)        # (B, N)
        for mode, val in self.pins.items():
            Xq[:, mode] = val
        K = self._k_grid()                              # (T, S)
        lam = self.a[None, :] + K @ self.Xi.T           # (T, 2N)
        lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]       # (T, N)
        gK = self.c + K @ self.ell + np.einsum("ti,ij,tj->t", K, self.Q, K)
        W = self._w_matrix()
        # exponent(b, t) = gK - (i/2hbar) lam_p.lam_q + (i/hbar) lam_p.x
        #                  - 1/2 (x - lam_q) W (x - lam_q)
        y = Xq[:, None, :] - lam_q[None, :, :]          # (B, T, N)
        quad = -0.5 * np.einsum("btn,nm,btm->bt", y, W, y)
        phase = (-0.5j / self.hbar) * np.sum(lam_p * lam_q, axis=1)[None, :] \
            + (1j / self.hbar) * np.einsum("bn,tn->bt", Xq, lam_p)
        return _logsumexp_complex(gK[None, :] + phase + quad, axis=1)

    # ----- 1D rejection sampler ----------------------------------------------

    def rejection_sample_1d(self, free_mode: int, n_samples: int,
                            rng: np.random.Generator,
                            batch: int = 4096) -> tuple[np.ndarray, dict]:
        """Sample y ~ |<..., q_free=y, ...|psi>|^2 with all other relevant
        coordinates pinned. Proposal: per-K positive Gaussian mixture with a
        Cauchy-Schwarz dominating constant (certified; empirically asserted).

        Returns (samples, diagnostics{M, acceptance, max_ratio, n_proposals,
        tail_bounds}).  The tail-bound entries are placeholders in V9a; keeping
        the shape stable lets V9b/V9c compose the BGL-style TV certificate
        without changing the sampler API.
        """
        n = len(self.a) // 2
        free_idx = free_mode
        assert free_idx not in self.pins, "cannot sample a coordinate that is already pinned"
        # build per-K 1D real-envelope structure at the pinned values
        K = self._k_grid()
        lam = self.a[None, :] + K @ self.Xi.T
        lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
        W = self._w_matrix()
        alpha = 0.5 * W[free_idx, free_idx]             # y^2 coeff (complex)
        # linear & const per K at pinned x_rest:
        x0 = np.zeros(n)
        for mode, val in self.pins.items():
            x0[mode] = val
        y0 = x0[None, :] - lam_q                        # (T, N), y at free slot = -lam_q + y
        rest = np.array([j for j in range(n) if j != free_idx])
        # exponent(y) = -alpha y^2 + beta_K y + gamma_K   (complex)
        beta = -(W[free_idx, rest] @ y0[:, rest].T) + W[free_idx, free_idx] * lam_q[:, free_idx] \
            + 1j / self.hbar * lam_p[:, free_idx]
        # gamma_K (the K-dependent constant) is folded in through
        # _per_k_log_envelope below — exact, avoids re-deriving it here.
        ar, br = float(alpha.real), beta.real
        sig2 = 1.0 / (2.0 * ar)                          # envelope Gaussian variance
        centers = br * sig2                              # per-K envelope centers
        # peak masses u_K (up to shared consts): vectorized closed-form Re(gamma_K).
        # Cauchy-Schwarz: |A(y)|^2 <= (sum_K u_K) * sum_K (t_K(y)^2 / u_K),
        # t_K^2/u_K is a Gaussian with variance sig2/2 -> proposal mixture.
        logu = self._per_k_log_envelope(free_idx, centers)
        logu -= np.max(logu)
        u = np.exp(logu)
        w = u / np.sum(u)
        logM = 2.0 * np.log(np.sum(u))                   # bound up to shared consts
        samples = np.empty(n_samples)
        got, n_prop, n_accept, max_ratio = 0, 0, 0, 0.0
        while got < n_samples:
            comp = rng.choice(len(w), size=batch, p=w)
            y = rng.normal(centers[comp], np.sqrt(sig2 / 2.0))
            Xq = np.tile(x0, (batch, 1))
            Xq[:, free_idx] = y
            logf = 2.0 * self.log_amplitude(Xq).real
            # log proposal (unnormalized, same const family as logM):
            d2 = (y[:, None] - centers[None, :]) ** 2
            logq_terms = logu[None, :] - d2 / sig2
            logq_shift = np.max(logq_terms, axis=1)
            logq = logq_shift + np.log(np.sum(np.exp(logq_terms - logq_shift[:, None]), axis=1))
            ratio = np.exp(logf - logq - logM)
            max_ratio = max(max_ratio, float(ratio.max(initial=0.0)))
            assert max_ratio <= 1.0 + 1e-6, "dominating bound violated: math bug"
            acc = rng.random(batch) < ratio
            n_accept += int(acc.sum())
            take = min(int(acc.sum()), n_samples - got)
            samples[got:got + take] = y[acc][:take]
            got += take
            n_prop += batch
        return samples, {
            "M": float(np.exp(logM)),
            "acceptance": n_accept / n_prop,
            "effective_acceptance": n_samples / n_prop,
            "n_accepted": int(n_accept),
            "max_ratio": max_ratio,
            "n_proposals": n_prop,
            "tail_bounds": {
                "proposal_truncation_tv": None,
                "theta_lattice_tail_tv": None,
            },
        }

    def rejection_sample_q(
        self,
        free_modes: list[int] | tuple[int, ...] | None,
        n_samples: int,
        rng: np.random.Generator,
        batch: int = 4096,
        conditioned_values: dict[int, float] | None = None,
        proposal_1d: str = "l1",
        l2_bins: int = 160,
        l2_scan_points_per_bin: int = 5,
        l2_scan_safety: float = 1.05,
        l2_tail_sigma: float = 9.0,
    ) -> tuple[np.ndarray, dict]:
        """Jointly sample all requested q coordinates using the ket oracle.

        This is exact for a terminal fixed-basis homodyne transcript when every
        coordinate not listed in ``free_modes`` is either already pinned or
        supplied through ``conditioned_values``.  The temporary conditioning
        dictionary is the gate-by-gate primitive: virtual q values condition the
        untouched live modes without turning them into physical measurements.
        """
        n = len(self.a) // 2
        if free_modes is None:
            free_modes = tuple(mode for mode in range(n) if mode not in self.pins)
        free_modes = tuple(int(mode) for mode in free_modes)
        if len(set(free_modes)) != len(free_modes):
            raise ValueError("free_modes contains duplicates.")
        conditioned = (
            {int(mode): float(value) for mode, value in conditioned_values.items()}
            if conditioned_values is not None
            else dict(self.pins)
        )
        for mode, value in self.pins.items():
            if int(mode) in free_modes:
                raise ValueError("free_modes overlaps physically pinned coordinates.")
            if int(mode) in conditioned and not np.isclose(conditioned[int(mode)], float(value), atol=1e-10):
                raise ValueError("conditioned_values disagrees with a physical pin.")
            conditioned[int(mode)] = float(value)
        pinned = set(conditioned)
        if pinned & set(free_modes):
            raise ValueError("free_modes overlaps pinned coordinates.")
        if set(free_modes) | pinned != set(range(n)):
            raise ValueError("all non-free q coordinates must be pinned.")

        if len(free_modes) == 1:
            if proposal_1d == "l1":
                return self._rejection_sample_q_1d_l1(
                    int(free_modes[0]),
                    n_samples,
                    rng,
                    batch=batch,
                    conditioned=conditioned,
                )
            if proposal_1d in {"l2_scan", "l2_certified"}:
                return self._rejection_sample_q_l2_certified(
                    (int(free_modes[0]),),
                    n_samples,
                    rng,
                    batch=batch,
                    conditioned=conditioned,
                    bins=l2_bins,
                    scan_points_per_bin=l2_scan_points_per_bin,
                    scan_safety=l2_scan_safety,
                    tail_sigma=l2_tail_sigma,
                    certified=(proposal_1d == "l2_certified"),
                )
            raise ValueError(f"unknown 1D proposal family {proposal_1d!r}")

        if proposal_1d in {"l2_scan", "l2_certified"}:
            if len(free_modes) > 2:
                raise ValueError("certified L2 is intentionally capped at r<=2 touched coordinates.")
            return self._rejection_sample_q_l2_certified(
                free_modes,
                n_samples,
                rng,
                batch=batch,
                conditioned=conditioned,
                bins=l2_bins,
                scan_points_per_bin=l2_scan_points_per_bin,
                scan_safety=l2_scan_safety,
                tail_sigma=l2_tail_sigma,
                certified=(proposal_1d == "l2_certified"),
            )

        if proposal_1d != "l1":
            raise ValueError(f"unknown proposal family {proposal_1d!r} for multi-coordinate sampling.")

        K = self._k_grid()
        lam = self.a[None, :] + K @ self.Xi.T
        lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
        gK = self.c + K @ self.ell + np.einsum("ti,ij,tj->t", K, self.Q, K)
        W = self._w_matrix()
        W_real = W.real
        free = np.array(free_modes, dtype=int)
        pinned_modes = np.array(sorted(conditioned), dtype=int)

        A_ff = W_real[np.ix_(free, free)]
        if len(pinned_modes):
            A_fp = W_real[np.ix_(free, pinned_modes)]
            x_pin = np.array([conditioned[int(mode)] for mode in pinned_modes], dtype=float)
            z_pin = x_pin[None, :] - lam_q[:, pinned_modes]
            centers = lam_q[:, free] - z_pin @ np.linalg.solve(A_ff, A_fp).T
        else:
            x_pin = np.zeros((len(K), 0), dtype=float)
            z_pin = x_pin
            centers = lam_q[:, free]
        W_ff = W[np.ix_(free, free)]
        if len(pinned_modes):
            W_fp = W[np.ix_(free, pinned_modes)]
            beta = lam_q[:, free] @ W_ff.T - z_pin @ W_fp.T + 1j / self.hbar * lam_p[:, free]
        else:
            beta = lam_q[:, free] @ W_ff.T + 1j / self.hbar * lam_p[:, free]
        x_at_center = np.zeros((len(K), n), dtype=float)
        for mode, value in conditioned.items():
            x_at_center[:, int(mode)] = float(value)
        x_at_center[:, free] = centers
        z_center = x_at_center - lam_q
        phase_at_center = (
            -0.5j / self.hbar * np.sum(lam_p * lam_q, axis=1)
            + 1j / self.hbar * np.einsum("tn,tn->t", x_at_center, lam_p)
        )
        exponent_at_center = (
            gK
            + phase_at_center
            - 0.5 * np.einsum("tn,nm,tm->t", z_center, W, z_center)
        )
        raw_logu = exponent_at_center.real
        phase_peak = exponent_at_center.imag
        groups = self._center_phase_groups_nd(
            centers,
            beta.imag,
            center_tol=1e-9,
            phase_tol=1e-9,
        )
        collapsed_centers = []
        collapsed_logu = []
        for group in groups:
            log_coeff = _logsumexp_complex_flat(raw_logu[group] + 1.0j * phase_peak[group])
            if np.isfinite(log_coeff.real):
                collapsed_centers.append(np.mean(centers[group], axis=0))
                collapsed_logu.append(float(log_coeff.real))
        if not collapsed_logu:
            raise ValueError("all ND collapsed proposal components cancelled")
        centers = np.asarray(collapsed_centers, dtype=float)
        logu = np.asarray(collapsed_logu, dtype=float)

        cov_prop = np.linalg.inv(2.0 * A_ff)
        chol = np.linalg.cholesky(cov_prop + 1e-15 * np.eye(len(free)))
        logu_shift = float(np.max(logu))
        logu -= logu_shift
        u = np.exp(logu)
        weights = u / np.sum(u)
        logM = 2.0 * logu_shift + np.log(np.sum(u))

        samples = np.empty((n_samples, len(free)))
        got, n_prop, n_accept, max_ratio = 0, 0, 0, 0.0
        x_template = np.zeros(n)
        for mode, value in conditioned.items():
            x_template[mode] = value
        while got < n_samples:
            comp = rng.choice(len(weights), size=batch, p=weights)
            y = centers[comp] + rng.normal(size=(batch, len(free))) @ chol.T
            Xq = np.tile(x_template, (batch, 1))
            Xq[:, free] = y
            logf = 2.0 * self.log_amplitude(Xq).real
            diff = y[:, None, :] - centers[None, :, :]
            quad = np.einsum("bti,ij,btj->bt", diff, A_ff, diff)
            logq_terms = logu[None, :] - quad
            logq_shift = np.max(logq_terms, axis=1)
            logq = logq_shift + np.log(np.sum(np.exp(logq_terms - logq_shift[:, None]), axis=1))
            ratio = np.exp(logf - logq - logM)
            max_ratio = max(max_ratio, float(ratio.max(initial=0.0)))
            assert max_ratio <= 1.0 + 1e-6, "joint dominating bound violated: math bug"
            accept = rng.random(batch) < ratio
            n_accept += int(np.sum(accept))
            take = min(int(np.sum(accept)), n_samples - got)
            samples[got:got + take] = y[accept][:take]
            got += take
            n_prop += batch

        return samples, {
            "M": float(np.exp(logM)),
            "acceptance": n_accept / n_prop,
            "effective_acceptance": n_samples / n_prop,
            "n_accepted": int(n_accept),
            "max_ratio": max_ratio,
            "n_proposals": n_prop,
            "free_modes": tuple(int(mode) for mode in free),
            "conditioned_modes": tuple(int(mode) for mode in pinned_modes),
            "proposal_family": "L1_center_phase_gradient_exact",
            "n_components_before": int(len(K)),
            "n_components_after": int(len(centers)),
            "n_center_phase_groups": int(len(groups)),
            "max_center_phase_degeneracy": int(max((len(group) for group in groups), default=0)),
            "tail_bounds": {
                "proposal_truncation_tv": None,
                "theta_lattice_tail_tv": None,
            },
        }

    def _one_d_l1_components(
        self,
        params: dict,
        *,
        center_tol: float = 1e-9,
        phase_tol: float = 1e-9,
    ) -> dict:
        centers = params["centers"]
        logu = params["logu"]
        beta = params["beta"]
        gamma = params["gamma"]
        groups = self._center_phase_groups(
            centers,
            beta.imag,
            center_tol=center_tol,
            phase_tol=phase_tol,
        )
        collapsed_centers = []
        collapsed_logu = []
        for group in groups:
            log_coeff = _logsumexp_complex_flat(logu[group] + 1.0j * gamma.imag[group])
            if np.isfinite(log_coeff.real):
                collapsed_centers.append(float(np.mean(centers[group])))
                collapsed_logu.append(float(log_coeff.real))
        if not collapsed_logu:
            raise ValueError("all 1D collapsed proposal components cancelled")

        collapsed_centers = np.asarray(collapsed_centers, dtype=float)
        raw_logu = np.asarray(collapsed_logu, dtype=float)
        logu_shift = float(np.max(raw_logu))
        shifted_logu = raw_logu - logu_shift
        u = np.exp(shifted_logu)
        weights = u / np.sum(u)
        logM = 2.0 * logu_shift + np.log(np.sum(u))
        return {
            "centers": collapsed_centers,
            "logu_raw": raw_logu,
            "logu": shifted_logu,
            "weights": weights,
            "logM": float(logM),
            "groups": groups,
        }

    def _l1_tail_bound_1d(self, components: dict, *, sig2: float, lo: float, hi: float) -> float:
        """Unnormalized outside-window upper bound induced by the L1 envelope."""
        scale = math.sqrt(float(sig2))
        total = 0.0
        for center, logu in zip(components["centers"], components["logu"], strict=True):
            left = 0.5 * math.erfc((float(center) - float(lo)) / scale)
            right = 0.5 * math.erfc((float(hi) - float(center)) / scale)
            total += math.exp(float(logu)) * math.sqrt(math.pi * float(sig2)) * (left + right)
        return float(math.exp(components["logM"]) * total)

    def _l2_scan_bound_1d(
        self,
        free_mode: int,
        params: dict,
        *,
        bins: int,
        scan_points_per_bin: int,
        scan_safety: float,
        tail_sigma: float,
    ) -> dict:
        centers = params["centers"]
        variance = float(params["variance"])
        sigma = math.sqrt(variance)
        lo = float(np.min(centers) - float(tail_sigma) * sigma)
        hi = float(np.max(centers) + float(tail_sigma) * sigma)
        if not hi > lo:
            mid = 0.5 * (hi + lo)
            lo, hi = mid - float(tail_sigma) * sigma, mid + float(tail_sigma) * sigma
        bins = int(bins)
        points_per_bin = max(2, int(scan_points_per_bin))
        bin_edges = np.linspace(lo, hi, bins + 1)

        local_t = np.linspace(0.0, 1.0, points_per_bin)
        scan_y = np.concatenate([
            bin_edges[b] + (bin_edges[b + 1] - bin_edges[b]) * local_t
            for b in range(bins)
        ])
        scan_bin = np.repeat(np.arange(bins), points_per_bin)
        Xq = np.tile(params["x0"], (len(scan_y), 1))
        Xq[:, int(free_mode)] = scan_y
        scan_logf = 2.0 * self.log_amplitude(Xq).real

        order = np.argsort(scan_y)
        dy = np.diff(scan_y[order])
        dlog = np.diff(scan_logf[order])
        finite = np.isfinite(dy) & (dy > 0) & np.isfinite(dlog)
        lipschitz = float(np.max(np.abs(dlog[finite] / dy[finite]), initial=0.0))
        max_mesh_gap = float(np.max(np.diff(local_t)) * np.max(np.diff(bin_edges)))
        margin = math.log(float(scan_safety)) + lipschitz * 0.5 * max_mesh_gap

        bin_log_upper = np.full(bins, -np.inf)
        for b in range(bins):
            values = scan_logf[scan_bin == b]
            if values.size:
                bin_log_upper[b] = float(np.max(values)) + margin

        validation_points = max(2 * bins + 1, bins * max(points_per_bin, 5) + 1)
        validation_y = np.linspace(lo, hi, validation_points)
        Xv = np.tile(params["x0"], (len(validation_y), 1))
        Xv[:, int(free_mode)] = validation_y
        validation_logf = 2.0 * self.log_amplitude(Xv).real
        validation_bin = np.clip(np.searchsorted(bin_edges, validation_y, side="right") - 1, 0, bins - 1)
        validation_log_ratio = validation_logf - bin_log_upper[validation_bin]
        for b in range(bins):
            values = validation_log_ratio[validation_bin == b]
            if values.size:
                excess = float(np.max(values))
                if excess > 0.0:
                    bin_log_upper[b] += excess + 1e-12
        validation_log_ratio = validation_logf - bin_log_upper[validation_bin]

        widths = np.diff(bin_edges)
        hist_log_area = _logsumexp_real_flat(bin_log_upper + np.log(widths))
        l1_components = self._one_d_l1_components(params)
        outside_bound = self._l1_tail_bound_1d(l1_components, sig2=1.0 / (2.0 * params["ar"]), lo=lo, hi=hi)
        return {
            "bin_edges": bin_edges,
            "bin_log_upper": bin_log_upper,
            "bin_widths": widths,
            "log_area": float(hist_log_area),
            "lo": lo,
            "hi": hi,
            "scan_lipschitz": lipschitz,
            "scan_margin": float(margin),
            "scan_safety": float(scan_safety),
            "scan_points_per_bin": int(points_per_bin),
            "validation_max_ratio": float(np.exp(np.max(validation_log_ratio))),
            "outside_l1_bound_unnormalized": outside_bound,
        }

    def _rejection_sample_q_l2_certified(
        self,
        free_modes: tuple[int, ...],
        n_samples: int,
        rng: np.random.Generator,
        *,
        batch: int,
        conditioned: dict[int, float],
        bins: int,
        scan_points_per_bin: int,
        scan_safety: float,
        tail_sigma: float,
        certified: bool,
    ) -> tuple[np.ndarray, dict]:
        """L2-style proposal with scan or descriptor-certified cell bounds.

        The proposal is piecewise uniform over a rectangular scan window.
        In practical scan mode, each cell upper bound is a local scan maximum
        plus safety.  In certified mode, it is computed from the
        fiber-collapsed positive envelope.  If the L2 area is worse than L1,
        the exact L1 sampler is used instead.
        """
        free_modes = tuple(int(mode) for mode in free_modes)
        params = self._q_term_parameters_nd(free_modes, conditioned)
        components = self._nd_l1_components(params)
        cells = self._make_l2_cells_nd(
            params,
            components,
            bins=bins,
            scan_points_per_bin=scan_points_per_bin,
            scan_safety=scan_safety,
            tail_sigma=tail_sigma,
            certified=certified,
        )
        if cells["log_area"] > components["log_l1_total_bound_area"]:
            samples, diag = self.rejection_sample_q(
                free_modes,
                n_samples,
                rng,
                batch=batch,
                conditioned_values=conditioned,
                proposal_1d="l1",
            )
            diag = dict(diag)
            diag.update(
                {
                    "proposal_family": (
                        "L2_certified_cell_bound_fallback_to_L1"
                        if certified
                        else "L2_scan_bound_fallback_to_L1"
                    ),
                    "l2_attempt_log_area": float(cells["log_area"]),
                    "l2_attempt_l1_log_area": float(components["log_l1_total_bound_area"]),
                    "l2_attempt_n_cells": int(cells["n_cells"]),
                    "l2_attempt_certificate_mode": str(cells["certificate_mode"]),
                }
            )
            return samples, diag
        weights = np.asarray(cells["weights"], dtype=float)
        weights /= np.sum(weights)
        lows = np.asarray(cells["lows"], dtype=float)
        widths = np.asarray(cells["widths"], dtype=float)
        log_upper = np.asarray(cells["log_upper"], dtype=float)
        free = np.asarray(cells["free"], dtype=int)

        samples = np.empty((n_samples, len(free)), dtype=float)
        got, n_prop, n_accept, max_ratio = 0, 0, 0, 0.0
        while got < n_samples:
            comp = rng.choice(len(weights), size=batch, p=weights)
            y = lows[comp] + rng.random((batch, len(free))) * widths[comp]
            Xq = np.tile(params["x0"], (batch, 1))
            Xq[:, free] = y
            logf = 2.0 * self.log_amplitude(Xq).real
            ratio = np.exp(logf - log_upper[comp])
            max_ratio = max(max_ratio, float(ratio.max(initial=0.0)))
            assert max_ratio <= 1.0 + 1e-6, "certified L2 cell bound violated: math bug"
            accept = rng.random(batch) < ratio
            n_accept += int(np.sum(accept))
            take = min(int(np.sum(accept)), n_samples - got)
            samples[got:got + take] = y[accept][:take]
            got += take
            n_prop += batch

        log_l1_total = float(cells["log_l1_total_bound_area"])
        log_l2_area = float(cells["log_area"])
        return samples, {
            "M": float(np.exp(log_l2_area)),
            "acceptance": n_accept / n_prop,
            "effective_acceptance": n_samples / n_prop,
            "n_accepted": int(n_accept),
            "max_ratio": max_ratio,
            "n_proposals": n_prop,
            "free_modes": tuple(int(mode) for mode in free),
            "conditioned_modes": tuple(sorted(int(mode) for mode in conditioned)),
            "proposal_family": "L2_certified_cell_bound" if certified else "L2_scan_bound",
            "certificate_mode": str(cells["certificate_mode"]),
            "scan_bins": int(bins),
            "side_bins": tuple(cells["side_bins"]),
            "n_cells": int(cells["n_cells"]),
            "scan_points_per_bin": int(cells["scan_points_per_bin"]),
            "scan_safety": float(cells["scan_safety"]),
            "scan_validation_max_ratio": float(cells["validation_max_ratio"]),
            "cell_radius_max": float(cells["cell_radius_max"]),
            "certificate_alpha_norm": float(cells["alpha_norm"]),
            "certificate_A_norm": float(cells["A_norm"]),
            "certificate_beta_norm_max": float(cells["beta_norm_max"]),
            "certificate_L_abar": float(cells["L_abar"]),
            "proposal_window": (
                tuple(float(v) for v in np.asarray(cells["lo"], dtype=float)),
                tuple(float(v) for v in np.asarray(cells["hi"], dtype=float)),
            ),
            "n_components_before": int(len(params["K"])),
            "n_components_after": int(len(components["centers"])),
            "n_center_phase_groups": int(len(components["groups"])),
            "max_center_phase_degeneracy": int(max((len(group) for group in components["groups"]), default=0)),
            "tail_bounds": {
                "proposal_truncation_tv": None,
                "outside_l1_bound_unnormalized": float(np.exp(log_l1_total)),
                "inside_l2_bound_unnormalized": float(np.exp(log_l2_area)),
                "theta_lattice_tail_tv": None,
            },
        }

    def _rejection_sample_q_1d_l1(
        self,
        free_mode: int,
        n_samples: int,
        rng: np.random.Generator,
        *,
        batch: int,
        conditioned: dict[int, float],
        center_tol: float = 1e-9,
        phase_tol: float = 1e-9,
    ) -> tuple[np.ndarray, dict]:
        """1D q rejection with exact center+phase-slope component collapse.

        Labels with the same real envelope center and the same measured-y phase
        slope differ only by a y-independent complex coefficient.  Summing that
        coefficient before applying Cauchy-Schwarz removes spectator K-grid
        scaling while keeping the same rigorous max_ratio assertion.
        """
        params = self._one_d_term_parameters(int(free_mode), conditioned)
        ar = float(params["ar"])
        sig2 = 1.0 / (2.0 * ar)
        components = self._one_d_l1_components(params, center_tol=center_tol, phase_tol=phase_tol)
        collapsed_centers = components["centers"]
        collapsed_logu = components["logu"]
        weights = components["weights"]
        logM = components["logM"]

        samples = np.empty((n_samples, 1), dtype=float)
        got, n_prop, n_accept, max_ratio = 0, 0, 0, 0.0
        x_template = params["x0"].copy()
        for mode, value in conditioned.items():
            x_template[int(mode)] = float(value)
        while got < n_samples:
            comp = rng.choice(len(weights), size=batch, p=weights)
            y = rng.normal(collapsed_centers[comp], np.sqrt(sig2 / 2.0))
            Xq = np.tile(x_template, (batch, 1))
            Xq[:, int(free_mode)] = y
            logf = 2.0 * self.log_amplitude(Xq).real
            d2 = (y[:, None] - collapsed_centers[None, :]) ** 2
            logq_terms = collapsed_logu[None, :] - d2 / sig2
            logq_shift = np.max(logq_terms, axis=1)
            logq = logq_shift + np.log(np.sum(np.exp(logq_terms - logq_shift[:, None]), axis=1))
            ratio = np.exp(logf - logq - logM)
            max_ratio = max(max_ratio, float(ratio.max(initial=0.0)))
            assert max_ratio <= 1.0 + 1e-6, "1D L1 dominating bound violated: math bug"
            accept = rng.random(batch) < ratio
            n_accept += int(np.sum(accept))
            take = min(int(np.sum(accept)), n_samples - got)
            samples[got:got + take, 0] = y[accept][:take]
            got += take
            n_prop += batch

        return samples, {
            "M": float(np.exp(logM)),
            "acceptance": n_accept / n_prop,
            "effective_acceptance": n_samples / n_prop,
            "n_accepted": int(n_accept),
            "max_ratio": max_ratio,
            "n_proposals": n_prop,
            "free_modes": (int(free_mode),),
            "conditioned_modes": tuple(sorted(int(mode) for mode in conditioned)),
            "proposal_family": "L1_center_phase_exact",
            "n_components_before": int(len(params["centers"])),
            "n_components_after": int(len(collapsed_centers)),
            "n_center_phase_groups": int(len(components["groups"])),
            "max_center_phase_degeneracy": int(max((len(group) for group in components["groups"]), default=0)),
            "tail_bounds": {
                "proposal_truncation_tv": None,
                "theta_lattice_tail_tv": None,
            },
        }

    def rejection_sample_2d(
        self,
        free_modes: list[int] | tuple[int, int],
        n_samples: int,
        rng: np.random.Generator,
        batch: int = 4096,
        conditioned_values: dict[int, float] | None = None,
        proposal_1d: str = "l1",
        l2_bins: int = 160,
        l2_scan_points_per_bin: int = 5,
        l2_scan_safety: float = 1.05,
        l2_tail_sigma: float = 9.0,
    ) -> tuple[np.ndarray, dict]:
        """Jointly resample a touched two-mode q pair.

        This is the CV gate-by-gate counterpart of BGL's touched-qubit update.
        The two coordinates must be sampled jointly; doing two sequential 1D
        draws would require a marginal over the other touched coordinate.
        """
        free_modes = tuple(int(mode) for mode in free_modes)
        if len(free_modes) != 2:
            raise ValueError(f"rejection_sample_2d expects exactly two free modes, got {free_modes}.")
        return self.rejection_sample_q(
            free_modes,
            n_samples,
            rng,
            batch=batch,
            conditioned_values=conditioned_values,
            proposal_1d=proposal_1d,
            l2_bins=l2_bins,
            l2_scan_points_per_bin=l2_scan_points_per_bin,
            l2_scan_safety=l2_scan_safety,
            l2_tail_sigma=l2_tail_sigma,
        )

    # ----- 1D proposal diagnostics/prototypes -------------------------------

    def _conditioned_q_template(self, conditioned_values: dict[int, float] | None = None) -> np.ndarray:
        n = len(self.a) // 2
        x0 = np.zeros(n, dtype=float)
        conditioned = (
            {int(mode): float(value) for mode, value in conditioned_values.items()}
            if conditioned_values is not None
            else {}
        )
        for mode, value in self.pins.items():
            if mode in conditioned and not np.isclose(conditioned[mode], value, atol=1e-10):
                raise ValueError("conditioned_values disagrees with a physical pin.")
            conditioned[int(mode)] = float(value)
        for mode, value in conditioned.items():
            x0[int(mode)] = float(value)
        return x0

    def _one_d_term_parameters(
        self,
        free_idx: int,
        conditioned_values: dict[int, float] | None = None,
    ) -> dict:
        """Return exact E_K(y) = -alpha y^2 + beta_K y + gamma_K parameters."""
        n = len(self.a) // 2
        if free_idx in self.pins:
            raise ValueError("cannot sample a coordinate that is physically pinned")
        x0 = self._conditioned_q_template(conditioned_values)
        x0[int(free_idx)] = 0.0
        K = self._k_grid()
        lam = self.a[None, :] + K @ self.Xi.T
        lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
        W = self._w_matrix()
        gK = self.c + K @ self.ell + np.einsum("ti,ij,tj->t", K, self.Q, K)
        z0 = x0[None, :] - lam_q
        alpha = 0.5 * W[free_idx, free_idx]
        beta = -(z0 @ W[:, free_idx]) + 1j / self.hbar * lam_p[:, free_idx]
        gamma = (
            gK
            - 0.5j / self.hbar * np.sum(lam_p * lam_q, axis=1)
            + 1j / self.hbar * (x0[None, :] * lam_p).sum(axis=1)
            - 0.5 * np.einsum("tn,nm,tm->t", z0, W, z0)
        )
        ar = float(alpha.real)
        if ar <= 0:
            raise ValueError(f"non-positive real quadratic coefficient for 1D proposal: {ar}")
        centers = beta.real / (2.0 * ar)
        logu = gamma.real + beta.real * beta.real / (4.0 * ar)
        return {
            "K": K,
            "x0": x0,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "centers": centers,
            "logu": logu,
            "variance": 1.0 / (4.0 * ar),
            "ar": ar,
        }

    def _q_term_parameters_nd(
        self,
        free_modes: tuple[int, ...],
        conditioned_values: dict[int, float] | None = None,
    ) -> dict:
        """Return E_K(y) = -1/2 y^T alpha y + beta_K^T y + gamma_K.

        This is the descriptor-level object used by both the exact L1
        fiber-collapse sampler and the certified L2 cell proposal.
        """
        n = len(self.a) // 2
        free = np.array(tuple(int(mode) for mode in free_modes), dtype=int)
        if free.ndim != 1 or len(free) == 0:
            raise ValueError("free_modes must be a non-empty tuple.")
        if len(set(map(int, free))) != len(free):
            raise ValueError("free_modes contains duplicates.")
        if any(int(mode) in self.pins for mode in free):
            raise ValueError("cannot sample a coordinate that is physically pinned")

        x0 = self._conditioned_q_template(conditioned_values)
        x0[free] = 0.0
        K = self._k_grid()
        lam = self.a[None, :] + K @ self.Xi.T
        lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
        W = self._w_matrix()
        gK = self.c + K @ self.ell + np.einsum("ti,ij,tj->t", K, self.Q, K)
        z0 = x0[None, :] - lam_q
        alpha = W[np.ix_(free, free)]
        beta = -(z0 @ W[:, free]) + 1j / self.hbar * lam_p[:, free]
        gamma = (
            gK
            - 0.5j / self.hbar * np.sum(lam_p * lam_q, axis=1)
            + 1j / self.hbar * (x0[None, :] * lam_p).sum(axis=1)
            - 0.5 * np.einsum("tn,nm,tm->t", z0, W, z0)
        )
        A = np.asarray(alpha.real, dtype=float)
        eig = np.linalg.eigvalsh(A)
        if float(np.min(eig)) <= 0.0:
            raise ValueError(f"non-positive real quadratic block for q proposal: min eig={np.min(eig)}")
        invA = np.linalg.inv(A)
        centers = beta.real @ invA.T
        logu = gamma.real + 0.5 * np.einsum("ti,ij,tj->t", beta.real, invA, beta.real)
        return {
            "K": K,
            "x0": x0,
            "free": free,
            "alpha": alpha,
            "A": A,
            "invA": invA,
            "beta": beta,
            "gamma": gamma,
            "centers": centers,
            "logu": logu,
            "cov_l1": 0.5 * invA,
        }

    def _nd_l1_components(
        self,
        params: dict,
        *,
        center_tol: float = 1e-9,
        phase_tol: float = 1e-9,
    ) -> dict:
        """Exact fiber collapse by full complex beta = center plus phase gradient."""
        centers = np.asarray(params["centers"], dtype=float)
        beta = np.asarray(params["beta"], dtype=complex)
        gamma = np.asarray(params["gamma"], dtype=complex)
        A = np.asarray(params["A"], dtype=float)
        invA = np.asarray(params["invA"], dtype=float)
        groups = self._center_phase_groups_nd(
            centers,
            beta.imag,
            center_tol=center_tol,
            phase_tol=phase_tol,
        )
        out_centers = []
        out_beta = []
        out_log_abs_coeff = []
        out_logu = []
        for group in groups:
            log_coeff = _logsumexp_complex_flat(gamma[group])
            if not np.isfinite(log_coeff.real):
                continue
            b = np.mean(beta[group], axis=0)
            center = np.mean(centers[group], axis=0)
            log_abs_coeff = float(log_coeff.real)
            logu = log_abs_coeff + 0.5 * float(b.real @ invA @ b.real)
            out_centers.append(center)
            out_beta.append(b)
            out_log_abs_coeff.append(log_abs_coeff)
            out_logu.append(logu)
        if not out_logu:
            raise ValueError("all ND collapsed proposal components cancelled")
        raw_logu = np.asarray(out_logu, dtype=float)
        logu_shift = float(np.max(raw_logu))
        shifted_logu = raw_logu - logu_shift
        weights = np.exp(shifted_logu)
        weights /= np.sum(weights)
        logsum_raw = _logsumexp_real_flat(raw_logu)
        sign, logdet = np.linalg.slogdet(A)
        if sign <= 0:
            raise ValueError("A block is not positive definite")
        dim = centers.shape[1]
        log_gaussian_kernel_area = 0.5 * dim * np.log(np.pi) - 0.5 * float(logdet)
        return {
            "groups": groups,
            "centers": np.asarray(out_centers, dtype=float),
            "beta": np.asarray(out_beta, dtype=complex),
            "log_abs_coeff": np.asarray(out_log_abs_coeff, dtype=float),
            "logu_raw": raw_logu,
            "logu": shifted_logu,
            "weights": weights,
            "logM": float(logu_shift + logsum_raw),
            "logsum_raw": float(logsum_raw),
            "log_l1_total_bound_area": float(2.0 * logsum_raw + log_gaussian_kernel_area),
        }

    @staticmethod
    def _log_abar_nd(points: np.ndarray, params: dict, components: dict) -> np.ndarray:
        """log Abar(y) for the positive fiber-collapsed amplitude envelope."""
        y = np.atleast_2d(np.asarray(points, dtype=float))
        A = np.asarray(params["A"], dtype=float)
        beta_re = np.asarray(components["beta"].real, dtype=float)
        log_abs = np.asarray(components["log_abs_coeff"], dtype=float)
        quad = -0.5 * np.einsum("bi,ij,bj->b", y, A, y)
        terms = log_abs[None, :] + quad[:, None] + y @ beta_re.T
        shift = np.max(terms, axis=1)
        return shift + np.log(np.sum(np.exp(terms - shift[:, None]), axis=1))

    def _make_l2_cells_nd(
        self,
        params: dict,
        components: dict,
        *,
        bins: int,
        scan_points_per_bin: int,
        scan_safety: float,
        tail_sigma: float,
        certified: bool,
    ) -> dict:
        """Rectangular L2 cells for r=1 or r=2.

        ``certified=False`` is the practical scan-validated proposal: cell
        heights are scan maxima plus a safety factor and runtime assertion.
        ``certified=True`` uses the descriptor-derived Abar derivative
        certificate from the note.
        """
        free = np.asarray(params["free"], dtype=int)
        dim = len(free)
        if dim not in (1, 2):
            raise ValueError("certified L2 cells are implemented only for r=1 or r=2")
        A = np.asarray(params["A"], dtype=float)
        alpha = np.asarray(params["alpha"], dtype=complex)
        centers = np.asarray(components["centers"], dtype=float)
        cov_l1 = np.asarray(params["cov_l1"], dtype=float)
        std = np.sqrt(np.maximum(np.diag(cov_l1), 1e-15))
        lo = np.min(centers, axis=0) - float(tail_sigma) * std
        hi = np.max(centers, axis=0) + float(tail_sigma) * std
        for j in range(dim):
            if not hi[j] > lo[j]:
                mid = 0.5 * (hi[j] + lo[j])
                lo[j], hi[j] = mid - float(tail_sigma) * std[j], mid + float(tail_sigma) * std[j]

        if dim == 1:
            side_bins = np.array([max(1, int(bins))], dtype=int)
        else:
            side = max(2, int(np.ceil(np.sqrt(max(1, int(bins))))))
            side_bins = np.array([side, side], dtype=int)
        edges = [np.linspace(lo[j], hi[j], int(side_bins[j]) + 1) for j in range(dim)]
        lows = []
        highs = []
        for index in np.ndindex(*(int(v) for v in side_bins)):
            lows.append([edges[j][index[j]] for j in range(dim)])
            highs.append([edges[j][index[j] + 1] for j in range(dim)])
        lows = np.asarray(lows, dtype=float)
        highs = np.asarray(highs, dtype=float)
        widths = highs - lows
        radii = 0.5 * np.linalg.norm(widths, axis=1)
        volumes = np.prod(widths, axis=1)

        corner_abs = np.maximum(np.abs(lo), np.abs(hi))
        Y = float(np.linalg.norm(corner_abs))
        alpha_norm = float(np.linalg.norm(alpha, ord=2))
        A_norm = float(np.linalg.norm(A, ord=2))
        beta_norm_max = float(np.max(np.linalg.norm(components["beta"], axis=1)))
        re_beta_norm_max = float(np.max(np.linalg.norm(components["beta"].real, axis=1)))
        L_abar = re_beta_norm_max + A_norm * Y

        # The theorem bounds every point by the value at a nearby scan point
        # plus a derivative margin.  Scanning inside each cell lets us pay the
        # subcell covering radius instead of the whole cell radius.
        m = max(2, int(scan_points_per_bin))
        m = min(m, 5 if dim == 2 else 9)
        local_axes = [np.linspace(0.0, 1.0, m) for _ in range(dim)]
        local = np.asarray(np.meshgrid(*local_axes, indexing="ij"), dtype=float).reshape(dim, -1).T
        sub_width = widths / max(m - 1, 1)
        sub_radii = 0.5 * np.linalg.norm(sub_width, axis=1)
        log_upper = np.full(len(lows), -np.inf, dtype=float)
        validation_max_ratio = 0.0
        for idx in range(len(log_upper)):
            pts = lows[idx][None, :] + local * widths[idx][None, :]
            Xv = np.tile(params["x0"], (len(pts), 1))
            Xv[:, free] = pts
            logf = 2.0 * self.log_amplitude(Xv).real
            if certified:
                log_abs_A = 0.5 * logf
                log_abar = self._log_abar_nd(pts, params, components)
                pbar = beta_norm_max + alpha_norm * (np.linalg.norm(pts, axis=1) + sub_radii[idx])
                log_deriv = np.full(len(pts), -np.inf, dtype=float)
                active = (sub_radii[idx] > 0.0) & (pbar > 0.0)
                log_deriv[active] = (
                    np.log(sub_radii[idx])
                    + np.log(pbar[active])
                    + log_abar[active]
                    + L_abar * sub_radii[idx]
                )
                log_amp_bound = np.logaddexp(log_abs_A, log_deriv)
                log_upper[idx] = float(np.max(2.0 * log_amp_bound)) + np.log(float(scan_safety))
            else:
                log_upper[idx] = float(np.max(logf)) + np.log(float(scan_safety))

            # Runtime audit on deterministic in-cell points.  In certified
            # mode this should already be dominated by the theorem; in scan
            # mode it is the first guard before random-sample max_ratio.
            excess = float(np.max(logf - log_upper[idx]))
            if excess > 0.0:
                log_upper[idx] += excess + 1e-12
            validation_max_ratio = max(validation_max_ratio, float(np.exp(np.max(logf - log_upper[idx]))))

        log_cell_mass = log_upper + np.log(volumes)
        log_area = _logsumexp_real_flat(log_cell_mass)
        return {
            "free": free,
            "lo": lo,
            "hi": hi,
            "lows": lows,
            "highs": highs,
            "widths": widths,
            "volumes": volumes,
            "log_upper": log_upper,
            "log_area": float(log_area),
            "log_cell_mass": log_cell_mass,
            "weights": np.exp(log_cell_mass - log_area),
            "side_bins": tuple(int(v) for v in side_bins),
            "n_cells": int(len(log_upper)),
            "cell_radius_max": float(np.max(radii)),
            "alpha_norm": alpha_norm,
            "A_norm": A_norm,
            "beta_norm_max": beta_norm_max,
            "L_abar": float(L_abar),
            "validation_max_ratio": validation_max_ratio,
            "scan_safety": float(scan_safety),
            "scan_points_per_bin": int(m),
            "certificate_mode": "analytic_abar" if certified else "scan_validation",
            "log_l1_total_bound_area": float(components["log_l1_total_bound_area"]),
        }

    @staticmethod
    def _center_groups(centers: np.ndarray, *, center_tol: float) -> list[np.ndarray]:
        if len(centers) == 0:
            return []
        keys = np.round(np.asarray(centers, dtype=float) / float(center_tol)).astype(np.int64)
        groups: dict[int, list[int]] = {}
        for idx, key in enumerate(keys):
            groups.setdefault(int(key), []).append(int(idx))
        return [np.asarray(values, dtype=int) for _key, values in sorted(groups.items())]

    @staticmethod
    def _center_phase_groups(
        centers: np.ndarray,
        phase_slopes: np.ndarray,
        *,
        center_tol: float,
        phase_tol: float,
    ) -> list[np.ndarray]:
        if len(centers) == 0:
            return []
        center_keys = np.round(np.asarray(centers, dtype=float) / float(center_tol)).astype(np.int64)
        phase_keys = np.round(np.asarray(phase_slopes, dtype=float) / float(phase_tol)).astype(np.int64)
        groups: dict[tuple[int, int], list[int]] = {}
        for idx, key in enumerate(zip(center_keys, phase_keys, strict=True)):
            groups.setdefault((int(key[0]), int(key[1])), []).append(int(idx))
        return [np.asarray(values, dtype=int) for _key, values in sorted(groups.items())]

    @staticmethod
    def _center_phase_groups_nd(
        centers: np.ndarray,
        phase_gradients: np.ndarray,
        *,
        center_tol: float,
        phase_tol: float,
    ) -> list[np.ndarray]:
        centers = np.asarray(centers, dtype=float)
        phase_gradients = np.asarray(phase_gradients, dtype=float)
        if centers.ndim != 2 or phase_gradients.shape != centers.shape:
            raise ValueError("centers and phase_gradients must be matching 2D arrays")
        if len(centers) == 0:
            return []
        center_keys = np.round(centers / float(center_tol)).astype(np.int64)
        phase_keys = np.round(phase_gradients / float(phase_tol)).astype(np.int64)
        groups: dict[tuple[int, ...], list[int]] = {}
        for idx in range(len(centers)):
            key = tuple(int(v) for v in np.concatenate([center_keys[idx], phase_keys[idx]]))
            groups.setdefault(key, []).append(int(idx))
        return [np.asarray(values, dtype=int) for _key, values in sorted(groups.items())]

    @staticmethod
    def _log_mixture_density_1d(y: np.ndarray, centers: np.ndarray, log_weights: np.ndarray, variance: float) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        centers = np.asarray(centers, dtype=float)
        log_weights = np.asarray(log_weights, dtype=float)
        log_weights = log_weights - _logsumexp_real_flat(log_weights)
        log_norm = -0.5 * np.log(2.0 * np.pi * variance)
        terms = log_weights[None, :] + log_norm - 0.5 * (y[:, None] - centers[None, :]) ** 2 / variance
        shift = np.max(terms, axis=1)
        return shift + np.log(np.sum(np.exp(terms - shift[:, None]), axis=1))

    @staticmethod
    def _normalise_grid_log_density(log_values: np.ndarray, axis: np.ndarray) -> np.ndarray:
        trap = getattr(np, "trapezoid", None) or np.trapz
        shift = float(np.max(log_values))
        values = np.exp(log_values - shift)
        area = float(trap(values, x=axis))
        return log_values - (shift + np.log(area))

    @staticmethod
    def _commensurate_frequency_quantum(
        phase_slopes: np.ndarray,
        *,
        tol: float = 1e-6,
        max_harmonic: int = 64,
    ) -> tuple[float, float] | None:
        slopes = np.asarray(phase_slopes, dtype=float)
        diffs = np.abs(slopes[:, None] - slopes[None, :]).ravel()
        diffs = diffs[diffs > float(tol)]
        if diffs.size == 0:
            return None
        best = None
        for diff in diffs:
            for harmonic in range(1, int(max_harmonic) + 1):
                quantum = float(diff) / float(harmonic)
                if quantum <= float(tol):
                    continue
                ratios = diffs / quantum
                residual = float(np.max(np.abs(ratios - np.round(ratios))))
                if residual <= float(tol) and (best is None or quantum > best[0]):
                    best = (quantum, residual)
        return best

    def one_d_proposal_grid_diagnostics(
        self,
        free_mode: int,
        *,
        conditioned_values: dict[int, float] | None = None,
        half_span: float | None = None,
        grid_points: int = 4001,
        center_tol: float = 1e-9,
        phase_tol: float = 1e-9,
        l2_bins: int = 160,
        l2_safety: float = 1.25,
    ) -> dict:
        """Compare 1D proposal families on a common dense grid.

        ``M_eff`` is computed for normalized target/proposal densities on the
        diagnostic grid, so 1 is ideal.  L2 is a scan-bound histogram proposal;
        L3 is a resonant/local-peak comb prototype used to diagnose when a
        dual-lattice proposal would be worthwhile.
        """
        params = self._one_d_term_parameters(int(free_mode), conditioned_values)
        centers = params["centers"]
        logu = params["logu"]
        phase_slopes = params["beta"].imag
        peak_phases = params["gamma"].imag
        variance = float(params["variance"])
        sigma = float(np.sqrt(variance))
        if half_span is None:
            lo = float(np.min(centers) - 8.0 * sigma)
            hi = float(np.max(centers) + 8.0 * sigma)
            if hi - lo < 16.0 * sigma:
                mid = 0.5 * (hi + lo)
                lo, hi = mid - 8.0 * sigma, mid + 8.0 * sigma
        else:
            lo, hi = -float(half_span), float(half_span)
        axis = np.linspace(lo, hi, int(grid_points))
        Xq = np.tile(params["x0"], (len(axis), 1))
        Xq[:, int(free_mode)] = axis
        log_target = 2.0 * self.log_amplitude(Xq).real
        log_target_norm = self._normalise_grid_log_density(log_target, axis)
        groups = self._center_groups(centers, center_tol=center_tol)
        phase_groups = self._center_phase_groups(
            centers,
            phase_slopes,
            center_tol=center_tol,
            phase_tol=phase_tol,
        )
        shifted_logu = logu - float(np.max(logu))
        legacy_flat_cs_M = float(np.exp(2.0 * _logsumexp_real_flat(shifted_logu)))

        def metric(log_prop_norm: np.ndarray, *, n_components: int, family: str, extra: dict | None = None) -> dict:
            log_ratio = log_target_norm - log_prop_norm
            out = {
                "family": family,
                "M_eff": float(np.exp(np.max(log_ratio))),
                "logM_eff": float(np.max(log_ratio)),
                "n_components": int(n_components),
                "n_center_groups": int(len(groups)),
                "max_center_degeneracy": int(max((len(g) for g in groups), default=0)),
            }
            if extra:
                out.update(extra)
            return out

        rows = []
        rows.append(metric(
            self._log_mixture_density_1d(axis, centers, logu, variance),
            n_components=len(centers),
            family="flat_cs",
        ))

        group_centers = np.array([float(np.mean(centers[g])) for g in groups], dtype=float)
        group_logw = np.array([_logsumexp_real_flat(logu[g]) for g in groups], dtype=float)
        log_prop_l1_positive = self._log_mixture_density_1d(axis, group_centers, group_logw, variance)
        rows.append(metric(
            log_prop_l1_positive,
            n_components=len(groups),
            family="L1_center_positive",
        ))

        phase_group_centers = np.array([float(np.mean(centers[g])) for g in phase_groups], dtype=float)
        phase_group_logw = np.array(
            [_logsumexp_complex_flat(logu[g] + 1.0j * peak_phases[g]).real for g in phase_groups],
            dtype=float,
        )
        rows.append(metric(
            self._log_mixture_density_1d(axis, phase_group_centers, phase_group_logw, variance),
            n_components=len(phase_groups),
            family="L1_center_phase_exact",
            extra={
                "n_center_phase_groups": int(len(phase_groups)),
                "max_center_phase_degeneracy": int(max((len(g) for g in phase_groups), default=0)),
            },
        ))

        # L2: a scan-bound piecewise-constant proposal.  This is the practical
        # phase-fiber collapse prototype: scan the ket-cheap 1D density, inflate
        # each bin by a Lipschitz-style safety factor, and sample from the
        # resulting histogram.
        bin_edges = np.linspace(lo, hi, int(l2_bins) + 1)
        bin_ids = np.clip(np.searchsorted(bin_edges, axis, side="right") - 1, 0, int(l2_bins) - 1)
        bin_log_upper = np.full(int(l2_bins), -np.inf)
        for b in range(int(l2_bins)):
            values = log_target[bin_ids == b]
            if values.size:
                bin_log_upper[b] = float(np.max(values)) + np.log(float(l2_safety))
        finite = np.isfinite(bin_log_upper)
        if not np.all(finite):
            nearest = np.interp(np.flatnonzero(~finite), np.flatnonzero(finite), bin_log_upper[finite])
            bin_log_upper[~finite] = nearest
        widths = np.diff(bin_edges)
        hist_log_area = _logsumexp_complex_flat(bin_log_upper + np.log(widths)).real
        log_prop_l2 = bin_log_upper[bin_ids] - hist_log_area
        rows.append(metric(
            log_prop_l2,
            n_components=int(l2_bins),
            family="L2_scan_bound",
            extra={"scan_bins": int(l2_bins), "scan_safety": float(l2_safety)},
        ))

        # L3: resonant/dual-comb prototype.  If phase frequencies are
        # commensurate, place peaks analytically on the dual period.  Otherwise
        # fall back to local maxima of the scanned density.  The broad L1
        # fallback keeps this an optimization diagnostic rather than a fragile
        # correctness path.
        y = log_target_norm
        resonant = self._commensurate_frequency_quantum(phase_slopes)
        resonant_period = np.nan
        resonant_residual = np.nan
        peak_floor = float(np.max(y) - 8.0)
        if resonant is not None:
            quantum, resonant_residual = resonant
            resonant_period = float(2.0 * np.pi / quantum)
            origin = float(axis[int(np.argmax(y))])
            first = int(np.floor((lo - origin) / resonant_period)) - 1
            last = int(np.ceil((hi - origin) / resonant_period)) + 1
            candidate_centers = origin + resonant_period * np.arange(first, last + 1)
            candidate_centers = candidate_centers[(candidate_centers >= lo) & (candidate_centers <= hi)]
            peak_logw_interp = np.interp(candidate_centers, axis, y)
            keep = peak_logw_interp >= peak_floor
            peak_centers = candidate_centers[keep]
            peak_logw = peak_logw_interp[keep]
            if peak_centers.size == 0:
                peak_centers = np.array([origin], dtype=float)
                peak_logw = np.array([float(np.max(y))], dtype=float)
        else:
            peak_mask = np.r_[False, (y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:]), False]
            peak_idx = np.flatnonzero(peak_mask)
            if peak_idx.size == 0:
                peak_idx = np.array([int(np.argmax(y))], dtype=int)
            peak_idx = peak_idx[y[peak_idx] >= peak_floor]
            if peak_idx.size == 0:
                peak_idx = np.array([int(np.argmax(y))], dtype=int)
            peak_centers = axis[peak_idx]
            peak_logw = y[peak_idx]
        if len(peak_centers) > 1:
            peak_spacing = float(np.median(np.diff(np.sort(peak_centers))))
            peak_var = max((0.25 * peak_spacing) ** 2, variance / 64.0)
        else:
            peak_spacing = np.nan
            peak_var = variance
        log_prop_peak = self._log_mixture_density_1d(axis, peak_centers, peak_logw, peak_var)
        if len(peak_centers) > 1:
            fallback_mass = 0.25
            log_prop_l3 = np.logaddexp(
                np.log1p(-fallback_mass) + log_prop_peak,
                np.log(fallback_mass) + log_prop_l1_positive,
            )
        else:
            fallback_mass = 1.0
            log_prop_l3 = log_prop_l1_positive
        rows.append(metric(
            log_prop_l3,
            n_components=len(peak_centers),
            family="L3_resonant_peak",
            extra={
                "peak_spacing": peak_spacing,
                "peak_variance": float(peak_var),
                "fallback_mass": float(fallback_mass),
                "resonant_period": resonant_period,
                "resonant_residual": resonant_residual,
            },
        ))

        return {
            "free_mode": int(free_mode),
            "grid": {"lo": lo, "hi": hi, "points": int(grid_points)},
            "variance": variance,
            "n_terms": int(len(centers)),
            "n_center_groups": int(len(groups)),
            "n_center_phase_groups": int(len(phase_groups)),
            "max_center_degeneracy": int(max((len(g) for g in groups), default=0)),
            "max_center_phase_degeneracy": int(max((len(g) for g in phase_groups), default=0)),
            "legacy_flat_cs_M": legacy_flat_cs_M,
            "rows": rows,
        }

    def _per_k_log_envelope(self, free_idx: int, centers: np.ndarray) -> np.ndarray:
        """Re(log term_K) at each K's own envelope center (peak height x mass).

        Closed form for exponent(y) = -alpha y^2 + beta_K y + gamma_K:
        Re(gamma_K) + Re(beta_K)^2 / (4 Re(alpha)).  The Weyl and displacement
        phases are purely imaginary here, so they drop under Re.
        """
        n = len(self.a) // 2
        K = self._k_grid()
        lam = self.a[None, :] + K @ self.Xi.T
        lam_q = lam[:, q_indices(len(self.a) // 2)]
        W_real = self._w_matrix().real
        gK = self.c + K @ self.ell + np.einsum("ti,ij,tj->t", K, self.Q, K)
        xtil = np.zeros(n)
        for mode, val in self.pins.items():
            xtil[mode] = val
        xtil[free_idx] = 0.0
        z0 = xtil[None, :] - lam_q
        re_gamma = gK.real - 0.5 * np.einsum("tn,nm,tm->t", z0, W_real, z0)
        re_beta = -(z0 @ W_real[:, free_idx])
        re_alpha = 0.5 * float(W_real[free_idx, free_idx])
        expected_centers = re_beta / (2.0 * re_alpha)
        if not np.allclose(expected_centers, centers, atol=1e-8, rtol=1e-8):
            raise AssertionError("closed-form envelope centers disagree with sampler setup")
        return re_gamma + re_beta * re_beta / (4.0 * re_alpha)


# ----- doubled bridge/referees -----------------------------------------------

def _doubled_factor_values(kmax: int) -> np.ndarray:
    ks = np.arange(-int(kmax), int(kmax) + 1)
    return np.array([(k, kb) for k in ks for kb in ks], dtype=float)


def pure_comb_doubled_parameters(state: PureCombState):
    """Dyad-lemma bridge parameters in CodeLattice variable layout.

    Variables are interleaved by factor: (k_0, kbar_0, k_1, kbar_1, ...).
    The returned arrays are enough both to instantiate CodeLatticeLCGState and
    to run an independent direct doubled finite sum for small kmax.
    """
    n = len(state.a) // 2
    S = state.Xi.shape[1]
    J = _j_matrix(n)
    Gram = state.Xi.T @ J.T @ state.V @ J @ state.Xi
    GJ = state.Xi.T @ J @ state.Xi

    matrix = np.zeros((2 * n, 2 * S), dtype=complex)
    ket_columns = 0.5 * state.Xi + 1.0j / state.hbar * (state.V @ J @ state.Xi)
    for j in range(S):
        matrix[:, 2 * j] = ket_columns[:, j]
        matrix[:, 2 * j + 1] = np.conjugate(ket_columns[:, j])

    log_linear = np.zeros(2 * S, dtype=complex)
    ket_linear = state.ell + 0.5j / state.hbar * (state.Xi.T @ J.T @ state.a)
    for j in range(S):
        log_linear[2 * j] = ket_linear[j]
        log_linear[2 * j + 1] = np.conjugate(ket_linear[j])

    Qkk = state.Q - Gram / (2.0 * state.hbar**2)
    Qbb = np.conjugate(state.Q) - Gram / (2.0 * state.hbar**2)
    Qkb = Gram / (2.0 * state.hbar**2) - 0.25j / state.hbar * GJ
    log_quad = np.zeros((2 * S, 2 * S), dtype=complex)
    for i in range(S):
        for j in range(S):
            log_quad[2 * i, 2 * j] = Qkk[i, j]
            log_quad[2 * i + 1, 2 * j + 1] = Qbb[i, j]
            log_quad[2 * i, 2 * j + 1] = Qkb[i, j]
            log_quad[2 * j + 1, 2 * i] = Qkb[i, j]
    log_quad = 0.5 * (log_quad + log_quad.T)

    factors = tuple(_doubled_factor_values(kmax) for kmax in state.kmax)
    return {
        "offset": np.asarray(state.a, dtype=complex),
        "matrix": matrix,
        "cov": np.asarray(state.V, dtype=complex),
        "log_const": complex(2.0 * np.real(state.c)),
        "log_linear": log_linear,
        "log_quad": log_quad,
        "factors": factors,
        "hbar": float(state.hbar),
    }


def _direct_doubled_indices(factors: tuple[np.ndarray, ...]) -> np.ndarray:
    if not factors:
        return np.zeros((1, 0), dtype=float)
    grids = np.meshgrid(*[np.arange(len(values)) for values in factors], indexing="ij")
    flat_factor_rows = np.stack([g.ravel() for g in grids], axis=1)
    out = np.empty((len(flat_factor_rows), sum(values.shape[1] for values in factors)), dtype=float)
    for row_idx, choices in enumerate(flat_factor_rows):
        out[row_idx] = np.concatenate([factors[f][choices[f]] for f in range(len(factors))])
    return out


def _eval_doubled_log_weights(params: dict, indices: np.ndarray) -> np.ndarray:
    return (
        params["log_const"]
        + indices @ params["log_linear"]
        + np.einsum("ti,ij,tj->t", indices, params["log_quad"], indices)
    )


def _q_wavefunction_log_prefactor(state: PureCombState) -> float:
    """Normalization prefactor missing from the q-amplitude oracle."""

    n = len(state.a) // 2
    sign, logdet = np.linalg.slogdet(state._w_matrix().real)
    if sign <= 0:
        raise ValueError("q-wavefunction real precision block is not positive definite.")
    return 0.25 * float(logdet) - 0.25 * n * float(np.log(np.pi))


def _full_q_term_exponents(state: PureCombState, xq: np.ndarray) -> np.ndarray:
    """Per-label exponents for the full q wavefunction at one q-vector."""

    n = len(state.a) // 2
    xq = np.asarray(xq, dtype=float).reshape(n)
    labels = state._k_grid()
    lam = state.a[None, :] + labels @ state.Xi.T
    lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
    gK = state.c + labels @ state.ell + np.einsum("ti,ij,tj->t", labels, state.Q, labels)
    y = xq[None, :] - lam_q
    quad = -0.5 * np.einsum("tn,nm,tm->t", y, state._w_matrix(), y)
    phase = (
        (-0.5j / state.hbar) * np.sum(lam_p * lam_q, axis=1)
        + (1.0j / state.hbar) * (xq[None, :] * lam_p).sum(axis=1)
    )
    return np.asarray(gK + phase + quad, dtype=complex)


def _conditional_atom_log_expansion(state: PureCombState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized atom coefficients and Gram logs after q-homodyne pins.

    A pinned branch is the partial q-evaluation of each Gaussian atom.  The
    resulting free-coordinate atom is generally not normalized, so we absorb
    the square root of its conditional norm into the coefficient and return a
    normalized Gram matrix in log form.
    """

    labels = state._k_grid()
    if not state.pins:
        raise ValueError("conditional atom expansion requires at least one q pin.")

    n = len(state.a) // 2
    pinned = {int(mode): float(value) for mode, value in state.pins.items()}
    free_modes = tuple(mode for mode in range(n) if mode not in pinned)
    log_prefactor = _q_wavefunction_log_prefactor(state)

    if not free_modes:
        xq = np.zeros(n, dtype=float)
        for mode, value in pinned.items():
            xq[mode] = value
        log_coeffs = _full_q_term_exponents(state, xq) + log_prefactor
        log_gram = np.zeros((len(labels), len(labels)), dtype=complex)
        return labels, np.asarray(log_coeffs, dtype=complex), log_gram

    params = state._q_term_parameters_nd(free_modes)
    beta = np.asarray(params["beta"], dtype=complex)
    gamma = np.asarray(params["gamma"], dtype=complex) + log_prefactor
    alpha = np.asarray(params["alpha"], dtype=complex)
    precision = 2.0 * alpha.real
    sign, logdet = np.linalg.slogdet(precision)
    if sign <= 0:
        raise ValueError("conditional atom precision block is not positive definite.")
    inv_precision = np.linalg.inv(precision)
    linear = beta[None, :, :] + np.conjugate(beta[:, None, :])
    log_h = (
        0.5 * len(free_modes) * np.log(2.0 * np.pi)
        - 0.5 * float(logdet)
        + 0.5 * np.einsum("bki,ij,bkj->bk", linear, inv_precision, linear)
    )
    diag = np.asarray(np.diag(log_h).real, dtype=float)
    log_coeffs = gamma + 0.5 * diag
    log_gram = log_h - 0.5 * diag[:, None] - 0.5 * diag[None, :]
    return labels, np.asarray(log_coeffs, dtype=complex), np.asarray(log_gram, dtype=complex)


def direct_doubled_log_norm(state: PureCombState) -> complex:
    if state.pins:
        _labels, log_coeffs, log_gram = _conditional_atom_log_expansion(state)
        pair_logs = np.conjugate(log_coeffs[:, None]) + log_gram + log_coeffs[None, :]
        return _logsumexp_complex_flat(pair_logs.ravel())
    params = pure_comb_doubled_parameters(state)
    indices = _direct_doubled_indices(params["factors"])
    return _logsumexp_complex_flat(_eval_doubled_log_weights(params, indices))


def atom_log_coefficients(state: PureCombState) -> tuple[np.ndarray, np.ndarray]:
    """Return finite-box atom labels and their complex log coefficients."""
    if state.pins:
        labels, log_coeffs, _log_gram = _conditional_atom_log_expansion(state)
        return labels, log_coeffs
    labels = state._k_grid()
    log_coeffs = (
        state.c
        + labels @ state.ell
        + np.einsum("ti,ij,tj->t", labels, state.Q, labels)
    )
    return labels, np.asarray(log_coeffs, dtype=complex)


def atom_log_mass(state: PureCombState) -> float:
    """Log atom mass ``log(sum_K |c_K|)`` for the finite-box descriptor."""
    _labels, log_coeffs = atom_log_coefficients(state)
    return _logsumexp_real_flat(log_coeffs.real)


def atom_extent_report(state: PureCombState, *, samples: int = 1) -> dict:
    """Constructive atom extent and BG-style sparsifier variance certificate."""
    samples = int(samples)
    if samples <= 0:
        raise ValueError("samples must be positive.")
    log_mass = atom_log_mass(state)
    log_mass_squared = 2.0 * log_mass
    log_norm = complex(direct_doubled_log_norm(state))
    if abs(log_norm.imag) > 1e-8:
        raise ValueError(f"atom extent expects a real norm, got log_norm={log_norm!r}")
    norm_squared = float(np.exp(log_norm.real))
    mass_squared = float(np.exp(log_mass_squared))
    variance_per_estimator = max(0.0, (mass_squared - norm_squared) / float(samples))
    normalized_variance = 0.0 if norm_squared == 0.0 else variance_per_estimator / norm_squared
    extent = np.inf if norm_squared == 0.0 else mass_squared / norm_squared
    return {
        "num_atoms": int(len(state._k_grid())),
        "conditioned_pins": {str(int(mode)): float(value) for mode, value in sorted(state.pins.items())},
        "free_modes": [int(mode) for mode in range(len(state.a) // 2) if mode not in state.pins],
        "log_atom_mass": float(log_mass),
        "atom_mass_squared": mass_squared,
        "log_norm_squared": float(log_norm.real),
        "norm_squared": norm_squared,
        "atom_extent": float(extent),
        "samples": samples,
        "variance_bound": float(mass_squared / float(samples)),
        "exact_variance": float(variance_per_estimator),
        "normalized_exact_variance": float(normalized_variance),
        "normalized_rms_error": float(np.sqrt(max(0.0, normalized_variance))),
    }


def atom_overlap_matrix(state: PureCombState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return labels, log coefficients, and the normalized Gaussian atom Gram.

    Unpinned states use the dyad bridge.  Pinned states first partially
    evaluate the q wavefunction, absorb each conditional atom norm into the
    coefficient, and return the Gram matrix of normalized conditional atoms.
    """
    if state.pins:
        labels, log_coeffs, log_gram = _conditional_atom_log_expansion(state)
        return labels, log_coeffs, np.exp(log_gram)

    labels, log_coeffs = atom_log_coefficients(state)
    params = pure_comb_doubled_parameters(state)
    if len(state.kmax) == 0:
        return labels, log_coeffs, np.ones((1, 1), dtype=complex)

    pair_rows = []
    for ket in labels:
        for bra in labels:
            row = np.empty(2 * labels.shape[1], dtype=float)
            row[0::2] = ket
            row[1::2] = bra
            pair_rows.append(row)
    pair_rows_arr = np.asarray(pair_rows, dtype=float)
    log_pair = _eval_doubled_log_weights(params, pair_rows_arr).reshape(len(labels), len(labels))
    log_overlap_ket_bra = log_pair - log_coeffs[:, None] - np.conjugate(log_coeffs[None, :])
    # Return Gram[bra, ket] = <G_bra|G_ket>, matching np.vdot(c, Gram @ c).
    return labels, log_coeffs, np.exp(log_overlap_ket_bra).T


def sample_atom_sparsifier_errors(
    state: PureCombState,
    *,
    samples: int,
    trials: int,
    rng: np.random.Generator,
) -> dict:
    """Monte Carlo check of the exact atom-sparsifier variance formula."""
    samples = int(samples)
    trials = int(trials)
    if samples <= 0 or trials <= 0:
        raise ValueError("samples and trials must be positive.")
    labels, log_coeffs, gram = atom_overlap_matrix(state)
    log_mass = atom_log_mass(state)
    coeffs = np.exp(log_coeffs)
    probs = np.exp(log_coeffs.real - log_mass)
    phases = np.exp(1.0j * log_coeffs.imag)
    atom_mass = float(np.exp(log_mass))
    errors = np.empty(trials, dtype=float)
    for trial in range(trials):
        picks = rng.choice(len(labels), size=samples, p=probs)
        est = np.zeros(len(labels), dtype=complex)
        np.add.at(est, picks, atom_mass * phases[picks] / float(samples))
        diff = est - coeffs
        err = np.vdot(diff, gram @ diff)
        errors[trial] = max(0.0, float(err.real))
    report = atom_extent_report(state, samples=samples)
    report.update(
        {
            "trials": trials,
            "mc_mean_error": float(np.mean(errors)),
            "mc_std_error": float(np.std(errors, ddof=1) / np.sqrt(trials)) if trials > 1 else 0.0,
            "mc_relative_error": float(
                abs(np.mean(errors) - report["exact_variance"]) / max(report["exact_variance"], 1e-300)
            ),
        }
    )
    return report


def tensor_product_pure_comb(*states: PureCombState) -> PureCombState:
    """Tensor product of finite-box descriptors in canonical qqpp order."""
    if not states:
        return PureCombState.vacuum_like(0, np.array([], dtype=float))
    hbar = states[0].hbar
    if any(abs(state.hbar - hbar) > 1e-12 for state in states):
        raise ValueError("all tensor factors must use the same hbar.")
    total_modes = sum(len(state.a) // 2 for state in states)
    total_dim = 2 * total_modes
    total_labels = sum(state.Xi.shape[1] for state in states)
    a = np.zeros(total_dim, dtype=float)
    Xi = np.zeros((total_dim, total_labels), dtype=float)
    V = np.zeros((total_dim, total_dim), dtype=float)
    ell = np.zeros(total_labels, dtype=complex)
    Q = np.zeros((total_labels, total_labels), dtype=complex)
    kmax: list[int] = []
    pins: dict[int, float] = {}
    label_pos = 0
    mode_pos = 0
    c = 0.0 + 0.0j
    for state in states:
        labels = state.Xi.shape[1]
        modes = len(state.a) // 2
        out_indices = np.concatenate(
            (
                np.arange(mode_pos, mode_pos + modes, dtype=int),
                total_modes + np.arange(mode_pos, mode_pos + modes, dtype=int),
            )
        )
        a[out_indices] = state.a
        Xi[out_indices, label_pos : label_pos + labels] = state.Xi
        V[np.ix_(out_indices, out_indices)] = state.V
        ell[label_pos : label_pos + labels] = state.ell
        Q[label_pos : label_pos + labels, label_pos : label_pos + labels] = state.Q
        kmax.extend(state.kmax)
        for mode, value in state.pins.items():
            pins[mode_pos + int(mode)] = float(value)
        c += state.c
        label_pos += labels
        mode_pos += modes
    return PureCombState(
        a=a,
        Xi=Xi,
        V=V,
        c=c,
        ell=ell,
        Q=Q,
        kmax=tuple(kmax),
        pins=pins,
        hbar=hbar,
    )


def direct_doubled_charfun(state: PureCombState, beta_qqpp: np.ndarray) -> complex:
    """Direct finite doubled-lattice characteristic in canonical qqpp data."""
    beta = np.asarray(beta_qqpp, dtype=complex)
    if state.pins:
        return _direct_pinned_charfun(state, beta)
    params = pure_comb_doubled_parameters(state)
    if beta.shape != params["offset"].shape:
        raise ValueError(f"Expected beta shape {params['offset'].shape}, got {beta.shape}.")
    indices = _direct_doubled_indices(params["factors"])
    logw = _eval_doubled_log_weights(params, indices)
    means = params["offset"][None, :] + indices @ params["matrix"].T
    gaussian = -0.5 * (beta @ params["cov"] @ beta)
    log_terms = logw + gaussian + 1.0j * (means @ beta)
    return complex(np.exp(_logsumexp_complex_flat(log_terms) - _logsumexp_complex_flat(logw)))


def direct_doubled_charfun_xpxp_hbar2(
    state: PureCombState,
    beta_xpxp_hbar2: np.ndarray,
) -> complex:
    """Legacy characteristic adapter for an explicitly labelled old probe."""

    return direct_doubled_charfun(state, beta_xpxp_hbar2_to_qqpp(beta_xpxp_hbar2))


def _direct_pinned_charfun(state: PureCombState, beta_qqpp: np.ndarray) -> complex:
    """Direct finite characteristic function after q-homodyne pins.

    The pinned state is the partially evaluated q-wavefunction.  For the free
    modes, each finite-box atom remains a Gaussian wavefunction

        exp(gamma_K + beta_K.y - 1/2 y.alpha.y),

    so each dyad matrix element of ``exp(i beta^T r)`` is a closed Gaussian
    integral.  Momentum components on pinned modes are not physical in the
    postselected output and are intentionally rejected.
    """

    beta = np.asarray(beta_qqpp, dtype=complex)
    n = len(state.a) // 2
    if beta.shape != (2 * n,):
        raise ValueError(f"Expected beta shape {(2 * n,)}, got {beta.shape}.")

    pinned = {int(mode): float(value) for mode, value in state.pins.items()}
    pinned_p = np.array([beta[p_index(mode, n)] for mode in pinned], dtype=complex)
    if pinned_p.size and float(np.max(np.abs(pinned_p))) > 1e-12:
        raise ValueError("characteristic momentum components on pinned modes are not supported.")

    free_modes = tuple(mode for mode in range(n) if mode not in pinned)
    classical_phase = 1.0j * sum(beta[q_index(mode, n)] * value for mode, value in pinned.items())
    if not free_modes:
        return complex(np.exp(classical_phase))

    params = state._q_term_parameters_nd(free_modes)
    alpha = np.asarray(params["alpha"], dtype=complex)
    atom_beta = np.asarray(params["beta"], dtype=complex)
    gamma = np.asarray(params["gamma"], dtype=complex) + _q_wavefunction_log_prefactor(state)

    free = np.asarray(free_modes, dtype=int)
    beta_q = beta[q_indices(n)[free]]
    beta_p = beta[p_indices(n)[free]]
    delta = state.hbar * beta_p
    precision = np.asarray((alpha + np.conjugate(alpha)).real, dtype=float)
    sign, logdet = np.linalg.slogdet(precision)
    if sign <= 0:
        raise ValueError("pinned characteristic precision block is not positive definite.")
    inv_precision = np.linalg.inv(precision)
    gaussian_area = 0.5 * len(free_modes) * np.log(2.0 * np.pi) - 0.5 * logdet

    ket_shift_const = atom_beta @ delta - 0.5 * (delta @ alpha @ delta)
    weyl_midpoint_phase = 1.0j * (beta_q @ delta) / 2.0
    linear = (
        np.conjugate(atom_beta)[:, None, :]
        + atom_beta[None, :, :]
        - (alpha @ delta)[None, None, :]
        + 1.0j * beta_q[None, None, :]
    )
    pair_logs = (
        np.conjugate(gamma)[:, None]
        + gamma[None, :]
        + ket_shift_const[None, :]
        + weyl_midpoint_phase
        + gaussian_area
        + 0.5 * np.einsum("bki,ij,bkj->bk", linear, inv_precision, linear)
    )
    log_num = _logsumexp_complex_flat(pair_logs.ravel())
    log_den = direct_doubled_log_norm(state)
    return complex(np.exp(classical_phase + log_num - log_den))


def direct_doubled_homodyne_log_density(
    state: PureCombState,
    modes: list[int] | tuple[int, ...],
    values: list[float] | tuple[float, ...] | np.ndarray,
) -> complex:
    """Joint q-homodyne transcript log-density by direct doubled enumeration."""
    modes = [int(mode) for mode in modes]
    values = np.asarray(values, dtype=complex)
    if values.shape != (len(modes),):
        raise ValueError(f"Expected {len(modes)} values, got {values.shape}.")
    params = pure_comb_doubled_parameters(state)
    q_idx = np.array([q_index(mode, len(state.a) // 2) for mode in modes], dtype=int)
    Vyy = params["cov"][np.ix_(q_idx, q_idx)]
    inv = np.linalg.inv(Vyy)
    _, logdet = np.linalg.slogdet(Vyy)
    if abs(np.imag(logdet)) > 1e-9:
        raise ValueError(f"homodyne covariance logdet is not real: {logdet}")
    indices = _direct_doubled_indices(params["factors"])
    logw = _eval_doubled_log_weights(params, indices)
    means = params["offset"][q_idx][None, :] + indices @ params["matrix"][q_idx, :].T
    diff = values[None, :] - means
    gauss = (
        -0.5 * np.einsum("ti,ij,tj->t", diff, inv, diff)
        -0.5 * len(modes) * np.log(2.0 * np.pi)
        -0.5 * logdet
    )
    return _logsumexp_complex_flat(logw + gauss) - _logsumexp_complex_flat(logw)


def direct_doubled_homodyne_log_density_xpxp_hbar2(
    state: PureCombState,
    modes: list[int] | tuple[int, ...],
    values_xpxp_hbar2: list[float] | tuple[float, ...] | np.ndarray,
) -> complex:
    """Legacy homodyne adapter for explicitly labelled hbar=2 q outcomes."""

    values = rescale_coordinate(
        np.asarray(values_xpxp_hbar2), hbar_from=LEGACY_XPXP_HBAR, hbar_to=HBAR
    )
    return direct_doubled_homodyne_log_density(state, modes, values)


def pure_comb_to_code_lattice(state: PureCombState, *, include_pins: bool = True):
    """Bridge canonical data into CodeLattice's explicit qpqp adapter boundary.

    ``CodeLatticeLCGState`` keeps its Gaussian arrays internally in qpqp order
    but records the physical hbar on the state.  Its public coefficient vectors
    are qqpp.  Therefore this bridge permutes only the coordinate axis and
    retains canonical ``hbar=1`` units; no raw native descriptor is leaked to
    the external representation.
    """
    try:
        from code_lattice_lcg_state import CodeLatticeLCGState, LatticeFactor
    except ModuleNotFoundError as exc:  # pragma: no cover - optional bridge
        raise ModuleNotFoundError(
            'The LCG bridge is not bundled with qomb. It depends on lcg_plus, which is not\n'
            'installable from PyPI. Install it from https://github.com/qpit/lcg_plus and add\n'
            'code_lattice_lcg_state.py to your path, or use the native theta backend instead.'
        ) from exc

    params = pure_comb_doubled_parameters(state)
    factors = tuple(
        LatticeFactor(
            name=f"K{j}",
            values=values,
            variable_names=(f"k{j}", f"kbar{j}"),
        )
        for j, values in enumerate(params["factors"])
    )
    bridged = CodeLatticeLCGState(
        offset=qqpp_to_qpqp(params["offset"]).copy(),
        matrix=qqpp_to_qpqp(params["matrix"].T).T.copy(),
        cov=qqpp_to_qpqp(params["cov"]).copy(),
        log_const=params["log_const"],
        log_linear=params["log_linear"].copy(),
        log_quad=params["log_quad"].copy(),
        factors=factors,
        code=None,
        hbar=params["hbar"],
        metadata={
            "source": "PureCombState dyad bridge",
            "input_ordering": "qqpp",
            "internal_ordering": "qpqp",
            "hbar": HBAR,
        },
    )
    if include_pins:
        active_modes = list(range(len(state.a) // 2))
        for original_mode, value in state.pins.items():
            current_mode = active_modes.index(int(original_mode))
            bridged.post_select_homodyne(current_mode, angle=0.0, result=float(value))
            active_modes.pop(current_mode)
    return bridged


def bridged_code_lattice_transcript_log_density(
    state: PureCombState,
    modes: list[int] | tuple[int, ...],
    values: list[float] | tuple[float, ...] | np.ndarray,
) -> complex:
    """Joint q-homodyne transcript density through bridged CodeLattice updates."""
    bridged = pure_comb_to_code_lattice(state, include_pins=False)
    before = complex(bridged.log_norm(first_factor_chunk=1))
    active_modes = list(range(len(state.a) // 2))
    for original_mode, value in zip(modes, values):
        current_mode = active_modes.index(int(original_mode))
        bridged.post_select_homodyne(current_mode, angle=0.0, result=float(value))
        active_modes.pop(current_mode)
    after = complex(bridged.log_norm(first_factor_chunk=1))
    return after - before


# ----- smoke tests ------------------------------------------------------------

def _direct_density_doubled(state: PureCombState, free_mode: int, ygrid: np.ndarray) -> np.ndarray:
    """Reference density by an explicit doubled-lattice sum.

    This deliberately does not call log_amplitude: it constructs all ket
    exponents E_K(y) and contracts sum_{K,K'} exp(E_K + conj(E_K')).  The
    formula is the same amplitude contract, but the contraction path is
    independent of the sampler's batched logsumexp.
    """
    n = len(state.a) // 2
    X = np.zeros((len(ygrid), n))
    X[:, free_mode] = ygrid
    for mode, val in state.pins.items():
        X[:, mode] = val
    K = state._k_grid()
    lam = state.a[None, :] + K @ state.Xi.T
    lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
    gK = state.c + K @ state.ell + np.einsum("ti,ij,tj->t", K, state.Q, K)
    W = state._w_matrix()
    y = X[:, None, :] - lam_q[None, :, :]
    quad = -0.5 * np.einsum("btn,nm,btm->bt", y, W, y)
    phase = (-0.5j / state.hbar) * np.sum(lam_p * lam_q, axis=1)[None, :] \
        + (1j / state.hbar) * np.einsum("bn,tn->bt", X, lam_p)
    exponents = gK[None, :] + phase + quad
    shift = np.max(exponents.real, axis=1)
    scaled = np.exp(exponents - shift[:, None])
    dens = np.einsum("bt,bu->b", scaled, np.conjugate(scaled)).real * np.exp(2.0 * shift)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return dens / trap(dens, ygrid)


def _direct_density_doubled_modes(
    state: PureCombState,
    free_modes: tuple[int, ...],
    axes: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Reference joint q-density on a tensor grid by explicit dyad contraction."""
    free_modes = tuple(int(mode) for mode in free_modes)
    if len(free_modes) != len(axes):
        raise ValueError("free_modes/axes rank mismatch")
    n = len(state.a) // 2
    mesh = np.meshgrid(*axes, indexing="ij")
    X = np.zeros((mesh[0].size, n), dtype=float)
    for mode, val in state.pins.items():
        X[:, int(mode)] = float(val)
    for pos, mode in enumerate(free_modes):
        X[:, mode] = mesh[pos].ravel()

    K = state._k_grid()
    lam = state.a[None, :] + K @ state.Xi.T
    lam_q, lam_p = lam[:, q_indices(n)], lam[:, p_indices(n)]
    gK = state.c + K @ state.ell + np.einsum("ti,ij,tj->t", K, state.Q, K)
    W = state._w_matrix()
    y = X[:, None, :] - lam_q[None, :, :]
    quad = -0.5 * np.einsum("btn,nm,btm->bt", y, W, y)
    phase = (-0.5j / state.hbar) * np.sum(lam_p * lam_q, axis=1)[None, :] \
        + (1j / state.hbar) * np.einsum("bn,tn->bt", X, lam_p)
    exponents = gK[None, :] + phase + quad
    shift = np.max(exponents.real, axis=1)
    scaled = np.exp(exponents - shift[:, None])
    dens = np.einsum("bt,bu->b", scaled, np.conjugate(scaled)).real * np.exp(2.0 * shift)
    density = dens.reshape(tuple(len(axis) for axis in axes))
    trap = getattr(np, "trapezoid", None) or np.trapz
    norm = density
    for axis_index in reversed(range(len(axes))):
        norm = trap(norm, axes[axis_index], axis=axis_index)
    return density / float(norm)


def _audit_w_matrix() -> None:
    """One-mode chirped Gaussian check for the W matrix convention."""
    vq = 0.8
    shear = 0.37
    st = PureCombState.vacuum_like(1, np.array([vq]))
    Smat = np.array([[1.0, 0.0], [shear, 1.0]])
    st.apply_symplectic(Smat)
    W = st._w_matrix()
    expected = np.array([[0.5 / vq - 1.0j * shear / HBAR]])
    assert np.allclose(W, expected, atol=1e-10), (W, expected)


def main() -> None:
    rng = np.random.default_rng(3)
    _audit_w_matrix()
    delta = np.sqrt(2.0 * np.pi * HBAR)
    # single qunaught sensor mode + one squeezed mode, one beamsplitter
    st = PureCombState.vacuum_like(1, np.array([0.5 * HBAR * np.exp(-1.0)]))
    st = st.append_comb_factor(np.array([0.0, delta]), kappa_env=0.35, kmax=5,
                               vq_core=0.5 * HBAR * np.exp(1.4))
    th = 0.6
    BS = _beamsplitter_qqpp(2, 0, 1, th)
    st.apply_symplectic(BS)
    st.pin_outcome(0, 0.4)          # condition mode-0 q at 0.4 (sampled-style)
    samples, diag = st.rejection_sample_1d(free_mode=1, n_samples=20000, rng=rng)
    print(f"acceptance={diag['acceptance']:.3f}  M={diag['M']:.3e}  "
          f"max_ratio={diag['max_ratio']:.3f}  proposals={diag['n_proposals']}")
    print(f"tail_bounds={diag['tail_bounds']}")
    lo, hi = np.quantile(samples, [0.001, 0.999])
    edges = np.linspace(lo, hi, 41)
    grid = np.linspace(lo - 2, hi + 2, 3001)
    dens = _direct_density_doubled(st, 1, grid)
    cdf = np.cumsum(dens) * (grid[1] - grid[0])
    expc = len(samples) * (np.interp(edges[1:], grid, cdf) - np.interp(edges[:-1], grid, cdf))
    counts, _ = np.histogram(samples, bins=edges)
    mask = expc > 25
    red = float(np.sum((counts[mask] - expc[mask]) ** 2 / expc[mask])) / (mask.sum() - 1)
    print(f"reduced chi^2 = {red:.2f}  {'PASS' if red < 1.6 else 'FAIL'}")

    st2 = PureCombState.vacuum_like(1, np.array([0.5 * HBAR * np.exp(-0.9)]))
    st2 = st2.append_comb_factor(np.array([0.0, delta]), kappa_env=0.37, kmax=2,
                                 vq_core=0.5 * HBAR * np.exp(1.0))
    st2 = st2.append_comb_factor(np.array([0.0, delta]), kappa_env=0.33, kmax=2,
                                 vq_core=0.5 * HBAR * np.exp(1.25))
    BS01 = _beamsplitter_qqpp(3, 0, 1, th)
    BS12 = _beamsplitter_qqpp(3, 1, 2, -0.41)
    st2.apply_symplectic(BS01)
    st2.apply_symplectic(BS12)
    st2.pin_outcome(0, -0.2)
    samples2, diag2 = st2.rejection_sample_2d((1, 2), n_samples=9000, rng=rng, batch=4096)
    print(f"2D acceptance={diag2['acceptance']:.3f}  M={diag2['M']:.3e}  "
          f"max_ratio={diag2['max_ratio']:.3f}  proposals={diag2['n_proposals']}")
    qlo = np.quantile(samples2, 0.001, axis=0) - 1.0
    qhi = np.quantile(samples2, 0.999, axis=0) + 1.0
    axes = (np.linspace(qlo[0], qhi[0], 161), np.linspace(qlo[1], qhi[1], 161))
    dens2 = _direct_density_doubled_modes(st2, (1, 2), axes)
    dx, dy = axes[0][1] - axes[0][0], axes[1][1] - axes[1][0]
    X, Y = np.meshgrid(axes[0], axes[1], indexing="ij")
    mean_ref = np.array([np.sum(X * dens2) * dx * dy, np.sum(Y * dens2) * dx * dy])
    centered = np.stack([X - mean_ref[0], Y - mean_ref[1]], axis=-1)
    cov_ref = np.einsum("abi,abj,ab->ij", centered, centered, dens2) * dx * dy
    mean_sample = samples2.mean(axis=0)
    cov_sample = np.cov(samples2.T)
    moment_err = max(
        float(np.max(np.abs(mean_sample - mean_ref))),
        float(np.max(np.abs(cov_sample - cov_ref))),
    )
    print(f"2D moment max error = {moment_err:.3f}  {'PASS' if moment_err < 0.25 else 'FAIL'}")
    ok = red < 1.6 and diag2["max_ratio"] <= 1.0 + 1e-6 and moment_err < 0.25
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
