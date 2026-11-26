# qomb phase-space conventions

This file is the repository-level contract for current public APIs and new
source material.  It supersedes older prose that described the original
GKPTheta implementation directly in `hbar = 2`, interleaved `xpxp` variables.
Those records remain valid historical evidence in their stated chart; they do
not define the current public convention.

## Canonical public chart

- `HBAR = 1`, so `[q_j, p_k] = i delta_jk` and vacuum covariance is `I/2`.
- `ORDERING = "qqpp"`:
  `r = (q_0, ..., q_{N-1}, p_0, ..., p_{N-1})^T`.
- The column-vector symplectic form is
  `J = [[0, I], [-I, 0]]`; a symplectic matrix satisfies `S.T @ J @ S == J`.
- Public coordinates, means, covariance matrices, physical displacements,
  Weyl/generator coefficients, and symplectic matrices are all tagged by this
  chart at the API boundary.

`qomb.conventions` is the executable authority: use `HBAR`, `ORDERING`,
and `symplectic_form(num_modes)` rather than embedding constants or index
arithmetic in new code.

## External and legacy adapters

`qpqp` is the interleaved external layout
`(q_0,p_0,q_1,p_1,...)`; `xpxp` is its historical spelling.  Convert order
only with `qqpp_to_qpqp` / `qpqp_to_qqpp`, or the explicitly named legacy
aliases `qqpp_to_xpxp` / `xpxp_to_qqpp`.

Some external libraries, including the wrapped `lcg_plus` Gaussian-data API,
also use `hbar = 2`.  Rescale with the named helpers, then permute at that
library boundary.  For a legacy `hbar = 2`, `xpxp` payload imported into the
canonical `hbar = 1`, `qqpp` chart, the scale factors are:

| Quantity | Legacy -> canonical | Helper |
| --- | --- | --- |
| coordinate, mean, physical displacement, affine shift | `1 / sqrt(2)` | `rescale_coordinate` |
| covariance | `1 / 2` | `rescale_covariance` |
| coefficient in invariant `beta.T @ r` | `sqrt(2)` | `rescale_generator` |
| symplectic matrix | permutation only | `xpxp_to_qqpp` |

The reverse transfer uses the inverse factors and `qqpp_to_xpxp`.  A lattice
row or descriptor field is not automatically a coordinate or a generator:
identify its physical role first, then use the corresponding adapter.  In
particular, descriptor gauge/amplitude fields must go through their dedicated
import factory rather than a blind array rescale.

## Historical numerical evidence

Archived reports, source notes, and retained datasets that state `hbar = 2`
or `xpxp` retain their original values, equations, and numerical claims.  They
are **legacy-chart evidence**, not new canonical output.  A current comparison
must name the ordering and `hbar` adapter used to bring that evidence into the
public chart; it must not relabel an old result as if it had been recomputed in
`hbar = 1`, `qqpp`.
