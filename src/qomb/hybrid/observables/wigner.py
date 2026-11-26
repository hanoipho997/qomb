"""Certified finite-grid Wigner request from the exact cross-theta characteristic.

Production path.  This module is generic for *any* one-mode coherent theta
superposition: it only calls the state's exact batched characteristic and then
performs a controlled two-dimensional FFT.  No coherent/cat closed form appears
here -- those live in :mod:`qomb.hybrid.referees.cat_wigner` so that
agreement is evidence rather than a tautology.

Certification boundary
----------------------
The backend profile certifies *operations* as exact.  A finite FFT of a
truncated characteristic is **not** exact, so every result produced here
carries ``Guarantee.CERTIFIED_APPROXIMATION`` together with the full
discretization record and residues.  The backend's global ``guarantee="exact"``
label must never be read as covering this request.

Transform convention
--------------------
With ``chi(beta) = Tr[rho exp(i(beta_q q + beta_p p))]`` and ``[q,p]=i``,

``W(r) = (2 pi)^-2 Int chi(beta) exp(-i beta.r) d^2 beta``,  ``Int W dX dP = 1``.

On matched centred grids this is exactly

``W = (2 pi)^-2 dbeta^2 fftshift(fft2(ifftshift(chi)))``

sampled at ``dr = 2 pi / (N dbeta)``.

Three independent error knobs, reported separately
--------------------------------------------------
* ``characteristic_spacing`` (``dbeta``) sets the periodic box ``+/- pi/dbeta``
  and therefore **aliasing**;
* ``characteristic_cutoff`` sets where ``chi`` is truncated to zero and
  therefore **truncation**;
* ``grid_points`` (``N``) sets the resolution ``dr`` only.

Truncation deserves care: for a cat state the interference terms of ``chi`` are
centred near ``|beta| = 2|alpha|``, not at the origin, so ``|chi|`` decays like
``exp(-(|beta|-2|alpha|)^2/2)`` and the cutoff must grow with ``|alpha|``.  The
result therefore reports the measured ``|chi|`` on the truncation boundary
rather than trusting any decay assumption.

The cutoff may be a scalar (square truncation) or a ``(cutoff_x, cutoff_p)``
pair (rectangular).  The pair exists because a square box is sized by whichever
axis decays slowest, which is pure waste when ``chi`` is anisotropic: only the
count of *evaluated* points changes, since ``chi`` is zero outside the cutoff
either way and the FFT always runs on the full grid.  Accuracy is unaffected and
both boundaries are still measured.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contracts import Guarantee
from ..states.sparse_theta import (
    OscillatorThetaMixture,
    SparseThetaKet,
    SparseThetaLimits,
)


@dataclass(frozen=True)
class WignerDiscretization:
    """Declared, validated discretization for a finite-grid Wigner request.

    ``characteristic_cutoff`` is either a scalar (a square truncation, the
    historical behaviour) or a ``(cutoff_x, cutoff_p)`` pair (a **rectangular**
    truncation).  The pair matters whenever ``chi`` is anisotropic: a squeezed
    state's characteristic is a long thin ridge, and a square box sized by the
    slow axis evaluates a large majority of points where ``|chi|`` is already
    numerically zero.  Truncating each axis on its own decay costs nothing in
    accuracy -- the discarded ``|chi|`` is measured on both boundaries either
    way -- and removes those wasted evaluations.

    The scalar is kept verbatim rather than widened to a pair, so a caller that
    passes a scalar sees byte-identical behaviour and an unchanged record.
    """

    characteristic_cutoff: float | tuple[float, float]
    characteristic_spacing: float
    grid_points: int

    def __post_init__(self) -> None:
        cutoff = self.characteristic_cutoff
        if isinstance(cutoff, (tuple, list, np.ndarray)):
            values = tuple(float(value) for value in cutoff)
            if len(values) != 2:
                raise ValueError(
                    "an anisotropic characteristic_cutoff must be a "
                    f"(cutoff_x, cutoff_p) pair; got {len(values)} values."
                )
            normalized: float | tuple[float, float] = values
        else:
            normalized = float(cutoff)
        spacing = float(self.characteristic_spacing)
        points = int(self.grid_points)
        pair = (normalized, normalized) if isinstance(normalized, float) else normalized
        for value in pair:
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("characteristic_cutoff must be positive and finite.")
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("characteristic_spacing must be positive and finite.")
        if points <= 0 or points % 2 != 0:
            raise ValueError("grid_points must be a positive even integer.")
        if 0.5 * points * spacing < max(pair):
            raise ValueError(
                f"grid_points={points} at spacing={spacing} spans |beta|<={0.5 * points * spacing}, "
                f"which cannot hold characteristic_cutoff={normalized}."
            )
        object.__setattr__(self, "characteristic_cutoff", normalized)
        object.__setattr__(self, "characteristic_spacing", spacing)
        object.__setattr__(self, "grid_points", points)

    @property
    def cutoff_xp(self) -> tuple[float, float]:
        """Return the truncation as an explicit ``(cutoff_x, cutoff_p)`` pair."""

        cutoff = self.characteristic_cutoff
        if isinstance(cutoff, tuple):
            return cutoff
        return (float(cutoff), float(cutoff))

    @property
    def is_anisotropic(self) -> bool:
        cutoff_x, cutoff_p = self.cutoff_xp
        return cutoff_x != cutoff_p

    @property
    def grid_spacing(self) -> float:
        """Wigner-grid spacing ``dr = 2 pi / (N dbeta)``."""

        return 2.0 * math.pi / (self.grid_points * self.characteristic_spacing)

    @property
    def grid_half_width(self) -> float:
        """Half-width of the periodic Wigner box, ``pi / dbeta``."""

        return math.pi / self.characteristic_spacing

    def axis(self) -> np.ndarray:
        return (np.arange(self.grid_points) - self.grid_points // 2) * self.grid_spacing

    def beta_axis(self) -> np.ndarray:
        return (
            np.arange(self.grid_points) - self.grid_points // 2
        ) * self.characteristic_spacing

    def as_dict(self) -> dict[str, Any]:
        cutoff_x, cutoff_p = self.cutoff_xp
        return {
            "characteristic_cutoff": self.characteristic_cutoff,
            "characteristic_cutoff_x": cutoff_x,
            "characteristic_cutoff_p": cutoff_p,
            "characteristic_cutoff_is_anisotropic": self.is_anisotropic,
            "characteristic_spacing": self.characteristic_spacing,
            "grid_points": self.grid_points,
            "grid_spacing": self.grid_spacing,
            "grid_half_width": self.grid_half_width,
            "characteristic_box_half_width": 0.5 * self.grid_points * self.characteristic_spacing,
        }


@dataclass(frozen=True)
class WignerGridResult:
    """A physical, integral-one Wigner array plus its certification record."""

    x: np.ndarray
    p: np.ndarray
    wigner: np.ndarray
    discretization: WignerDiscretization
    guarantee: Guarantee
    diagnostics: Mapping[str, Any]

    @property
    def display_array(self) -> np.ndarray:
        """Return ``pi W``, the parity-centred display scaling.

        The stored :attr:`wigner` is the physical integral-one array.  The
        source figure uses a parity-centred colour scale on which the even cat
        reaches ``+1`` and the odd cat ``-1`` at the origin; that is exactly
        ``pi W`` in this convention.  This is a display layer only.
        """

        return math.pi * self.wigner

    def value_at_origin(self) -> float:
        index = self.discretization.grid_points // 2
        return float(self.wigner[index, index])

    def parity_at_origin(self) -> float:
        """Return ``pi W(0,0)``, i.e. the photon-parity expectation."""

        return math.pi * self.value_at_origin()


def _as_mixture(state: Any) -> OscillatorThetaMixture:
    if isinstance(state, OscillatorThetaMixture):
        return state
    if isinstance(state, SparseThetaKet):
        return state.trace_qubits()
    raise TypeError(
        "wigner_grid needs a SparseThetaKet or OscillatorThetaMixture, "
        f"got {type(state).__name__}."
    )


def wigner_grid(
    state: Any,
    *,
    characteristic_cutoff: float,
    characteristic_spacing: float = 0.25,
    grid_points: int = 256,
    normalize: bool = True,
    report_box: float | None = None,
    convergence: bool = True,
    coalesce: bool = True,
    limits: SparseThetaLimits | None = None,
) -> WignerGridResult:
    """Return a certified finite-grid Wigner function for a one-mode state.

    ``normalize=True`` divides by the exact norm, giving the normalized
    conditional Wigner function.  ``normalize=False`` keeps the subnormalized
    branch weight, which is the PRX conditional-Wigner convention.

    ``report_box`` restricts the residues/convergence figures to
    ``|X|,|P| <= report_box``; the returned array always spans the full
    periodic box.

    Resource policy
    ---------------
    A Wigner grid is the most expensive query this package offers: it costs
    ``work = K * P`` theta contractions, where ``K`` is the number of evaluated
    characteristic points and ``P = sum_b n_b^2`` counts the cross-component
    contractions per point.  Both are checked against the state's own
    :class:`~qomb.hybrid.states.SparseThetaLimits` **before** the first
    contraction, so an over-budget request fails immediately instead of after
    minutes of work.

    ``coalesce=True`` (the default) first applies the exact Gaussian coalescing
    identity, which can only lower ``P``; the preflight then judges the work
    that will actually be performed.  ``limits`` overrides the state's policy
    for this one call.  It is never raised silently: the active limits and the
    full ``K``/``P``/``work`` estimate are always reported in the diagnostics.
    """

    mixture = _as_mixture(state)
    if mixture.num_modes != 1:
        raise NotImplementedError(
            "the certified Wigner request currently supports one mode only; "
            f"got {mixture.num_modes} modes."
        )
    discretization = WignerDiscretization(
        characteristic_cutoff=characteristic_cutoff,
        characteristic_spacing=characteristic_spacing,
        grid_points=grid_points,
    )

    beta_axis = discretization.beta_axis()
    beta_x, beta_p = np.meshgrid(beta_axis, beta_axis, indexing="ij")
    cutoff_x, cutoff_p = discretization.cutoff_xp
    inside = (np.abs(beta_x) <= cutoff_x) & (np.abs(beta_p) <= cutoff_p)

    points = np.stack([beta_x[inside], beta_p[inside]], axis=1)

    # ---- fail before contraction -------------------------------------------
    # Coalescing is pure descriptor algebra and performs no contraction, so it
    # is safe to run ahead of the preflight -- and it must, or the preflight
    # would judge work that is never performed.
    raw_components = mixture.theta_components
    raw_pairs = mixture.pair_contractions
    if coalesce:
        mixture = mixture.coalesce_exact_gaussian_components()
    if limits is not None:
        mixture = OscillatorThetaMixture(mixture.branches, limits)
    active_limits = mixture.limits or SparseThetaLimits()

    query_points = int(points.shape[0])
    pairs_per_point = mixture.pair_contractions
    # A centred grid always contains beta=0, so the normalization reuses the
    # zero-harmonic sample rather than paying for a separate contraction.
    needs_separate_norm = bool(normalize) and not bool(
        np.any(np.all(points == 0.0, axis=1))
    )
    work_units = pairs_per_point * (query_points + int(needs_separate_norm))
    resource_record = {
        "query_points_K": query_points,
        "raw_theta_components": raw_components,
        "coalesced_theta_components": mixture.theta_components,
        "coalescing_applied": bool(coalesce),
        "raw_pair_contractions_per_point": raw_pairs,
        "pair_contractions_per_point_P": pairs_per_point,
        "separate_norm_contraction": needs_separate_norm,
        "work_units": int(work_units),
        "work_units_formula": "work = K * P, P = sum_b n_b^2 after exact coalescing",
        "limits_source": "explicit override" if limits is not None else "propagated from state",
        "max_query_points": int(active_limits.max_query_points),
        "max_query_work_units": int(active_limits.max_query_work_units),
    }
    try:
        mixture.preflight_query(
            "wigner_grid", points=query_points, work_units=int(work_units)
        )
    except Exception as exc:  # re-raised unchanged; annotated for the caller
        exc.wigner_resource_record = dict(resource_record)  # type: ignore[attr-defined]
        exc.wigner_resource_record["rejected"] = True
        raise

    values, characteristic_stats = mixture.characteristic_many(
        points, normalize=normalize, return_stats=True
    )

    chi = np.zeros(beta_x.shape, dtype=complex)
    chi[inside] = values

    # Truncation witness: the largest |chi| actually discarded is bounded below
    # by its value on the outermost evaluated ring, which is measured, not
    # assumed.  This is what makes the cutoff defensible for any state.
    # Each axis is judged on its own boundary, so a rectangular truncation is
    # witnessed exactly as strictly as a square one: the reported modulus is the
    # largest |chi| discarded on *either* face.
    spacing = discretization.characteristic_spacing
    ring = inside & (
        (np.abs(np.abs(beta_x) - cutoff_x) < spacing)
        | (np.abs(np.abs(beta_p) - cutoff_p) < spacing)
    )
    boundary_modulus = float(np.max(np.abs(chi[ring]))) if np.any(ring) else 0.0

    # Hermiticity of rho implies chi(-beta) = conj(chi(beta)).  The centred grid
    # has no partner for the most negative index, so compare the symmetric part.
    symmetric = slice(1, discretization.grid_points)
    chi_sym = chi[symmetric, symmetric]
    conjugate_residue = float(
        np.max(np.abs(chi_sym - np.conjugate(chi_sym[::-1, ::-1])))
    ) if chi_sym.size else 0.0

    wigner_complex = _fft_wigner(chi, spacing)
    axis = discretization.axis()

    mask = _report_mask(axis, report_box)
    max_imaginary = float(np.max(np.abs(wigner_complex[mask].imag)))
    wigner_real = np.asarray(wigner_complex.real, dtype=float)
    integrated_mass = float(np.sum(wigner_real) * discretization.grid_spacing ** 2)

    # Direct aliasing witness at the *production* spacing.  The FFT result is
    # periodic with period 2*pi/dbeta, so the error from wrapped images is
    # governed by how much of |W| survives out at the box edge.  If the state
    # has decayed to numerical zero there, no appreciable mass can wrap around.
    edge = np.zeros(wigner_real.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    box_edge_modulus = float(np.max(np.abs(wigner_complex[edge])))

    convergence_diagnostics: dict[str, Any] = {}
    if convergence:
        convergence_diagnostics = _convergence_diagnostics(
            chi, beta_x, beta_p, discretization, wigner_complex, mask, report_box
        )

    diagnostics = {
        "backend": "qomb-native-cross-theta-characteristic-fft",
        "convention": {
            "commutator": "[q,p]=i (hbar=1)",
            "annihilation": "a=(q+i p)/sqrt(2)",
            "axes": "physical canonical (q, p), qqpp ordering",
            "characteristic": "chi(beta)=Tr[rho exp(i(beta_q q + beta_p p))]",
            "transform": "W(r)=(2*pi)^-2 Int chi(beta) exp(-i beta.r) d^2beta",
            "normalization": "Int W dq dp = 1 (physical); display layer is pi*W",
        },
        **discretization.as_dict(),
        "normalized": bool(normalize),
        "characteristic_evaluations": int(points.shape[0]),
        "characteristic_grid_cells": int(chi.size),
        "characteristic_boundary_max_modulus": boundary_modulus,
        "characteristic_boundary_note": (
            "measured |chi| on the outermost evaluated ring; this is the "
            "magnitude actually discarded by the cutoff, measured rather than "
            "assumed from any decay law"
        ),
        "characteristic_conjugate_symmetry_residue": conjugate_residue,
        "wigner_box_edge_max_modulus": box_edge_modulus,
        "wigner_box_edge_note": (
            "primary aliasing witness at the production spacing: the FFT result "
            "is periodic with period 2*pi/dbeta, so negligible |W| at the box "
            "edge means negligible wrapped mass"
        ),
        "integrated_mass": integrated_mass,
        "integrated_mass_error": abs(integrated_mass - 1.0) if normalize else None,
        "integrated_mass_note": (
            "the full-box sum equals chi(0) exactly by the DFT identity, so it "
            "certifies normalization and FFT scaling but is insensitive to truncation"
        ),
        "max_imaginary_residue": max_imaginary,
        "report_box": None if report_box is None else float(report_box),
        "theta_characteristic_stats": dict(characteristic_stats),
        "resource_preflight": dict(resource_record),
        **convergence_diagnostics,
    }
    return WignerGridResult(
        x=axis,
        p=axis,
        wigner=wigner_real,
        discretization=discretization,
        guarantee=Guarantee.CERTIFIED_APPROXIMATION,
        diagnostics=diagnostics,
    )


def _fft_wigner(chi: np.ndarray, spacing: float) -> np.ndarray:
    """Return the centred inverse transform of ``chi`` sampled on a centred grid."""

    return (
        np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(chi)))
        * spacing ** 2
        / (2.0 * math.pi) ** 2
    )


def _report_mask(axis: np.ndarray, report_box: float | None) -> np.ndarray:
    if report_box is None:
        return np.ones((axis.size, axis.size), dtype=bool)
    x, p = np.meshgrid(axis, axis, indexing="ij")
    return (np.abs(x) <= float(report_box)) & (np.abs(p) <= float(report_box))


def _convergence_diagnostics(
    chi: np.ndarray,
    beta_x: np.ndarray,
    beta_p: np.ndarray,
    discretization: WignerDiscretization,
    wigner_complex: np.ndarray,
    mask: np.ndarray,
    report_box: float | None,
) -> dict[str, Any]:
    """Return truncation and aliasing convergence figures.

    Both comparisons reuse the characteristic samples already evaluated, so
    they cost two extra FFTs and zero additional theta contractions:

    * a reduced cutoff is a strict subset of the evaluated points;
    * doubling the spacing is every second sample, which preserves ``dr`` and
      halves the periodic box, so the coarse result can be compared on the
      shared grid points directly.
    """

    spacing = discretization.characteristic_spacing
    cutoff_x, cutoff_p = discretization.cutoff_xp

    # Each axis is reduced by the same factor, so the refinement sequence keeps
    # the truncation's aspect ratio and stays a strict subset of the samples.
    reduced_x, reduced_p = 0.75 * cutoff_x, 0.75 * cutoff_p
    reduced = np.where(
        (np.abs(beta_x) <= reduced_x) & (np.abs(beta_p) <= reduced_p), chi, 0.0
    )
    reduced_wigner = _fft_wigner(reduced, spacing)
    cutoff_delta = float(np.max(np.abs(reduced_wigner[mask] - wigner_complex[mask])))

    coarse_delta: float | None = None
    coarse_points = discretization.grid_points // 2
    if coarse_points >= 2 and discretization.grid_points % 2 == 0:
        # Every second sample: dbeta -> 2 dbeta, N -> N/2, dr unchanged.
        coarse_chi = chi[::2, ::2]
        if coarse_chi.shape[0] == coarse_points:
            coarse_wigner = _fft_wigner(coarse_chi, 2.0 * spacing)
            # Halving N while doubling dbeta leaves dr unchanged, so the coarse
            # grid is the centred sub-block of the fine grid.
            coarse_axis = (np.arange(coarse_points) - coarse_points // 2) * (
                2.0 * math.pi / (coarse_points * 2.0 * spacing)
            )
            offset = (discretization.grid_points - coarse_points) // 2
            fine_slice = wigner_complex[
                offset : offset + coarse_points, offset : offset + coarse_points
            ]
            coarse_mask = _report_mask(coarse_axis, report_box)
            coarse_delta = float(
                np.max(np.abs(coarse_wigner[coarse_mask] - fine_slice[coarse_mask]))
            )

    return {
        "convergence_reduced_cutoff": (
            (reduced_x, reduced_p) if discretization.is_anisotropic else reduced_x
        ),
        "convergence_reduced_cutoff_x": reduced_x,
        "convergence_reduced_cutoff_p": reduced_p,
        "convergence_cutoff_max_delta": cutoff_delta,
        "convergence_doubled_spacing": 2.0 * spacing,
        "convergence_spacing_max_delta": coarse_delta,
        "convergence_note": (
            "cutoff delta is a truncation refinement sequence (delta to a "
            "deliberately reduced cutoff, reusing a subset of the samples); "
            "spacing delta is a sensitivity demonstration against a "
            "deliberately degraded box (2*dbeta halves the box, so a large "
            "value shows the diagnostic has teeth and does NOT indicate error "
            "at the production spacing -- for that see wigner_box_edge_max_modulus)"
        ),
    }
