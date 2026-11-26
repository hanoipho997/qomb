"""Joint qubit--theta state representations for hybrid correctness backends."""

from .cross_marginal import cross_gaussian_comb_q_marginal_log
from .sparse_theta import (
    OscillatorThetaMixture,
    SparseThetaKet,
    SparseThetaLimits,
    SparseThetaResourceError,
    SparseThetaTelemetry,
    ThetaComponent,
    ThetaSuperposition,
)

__all__ = [
    "cross_gaussian_comb_q_marginal_log",
    "OscillatorThetaMixture",
    "SparseThetaKet",
    "SparseThetaLimits",
    "SparseThetaResourceError",
    "SparseThetaTelemetry",
    "ThetaComponent",
    "ThetaSuperposition",
]
