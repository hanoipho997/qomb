"""Independent small-system referees for hybrid protocols.

Referees are independent oracles, not GKPTheta capabilities.  In particular
``bose_hubbard`` is a dense NumPy propagator used to check an external
simulator; it does not imply the theta backend can execute that model.
"""

from .bjerrum_grid import (
    BjerrumGridState,
    GKPFitResult,
    GridThetaComparison,
    WignerGrid,
    compare_grid_to_sparse_theta,
    sample_sparse_theta_branches,
)
from .bose_hubbard import (
    TUTORIAL_INITIAL_OCCUPATION,
    BoseHubbardModel,
    fixed_number_basis,
    occupation_expectations,
    sector_dimension,
    total_number,
    tutorial_model,
)
from .displaced_squeezed import (
    DisplacedSqueezedEnsemble,
    EnsembleMixture,
    GridWavefunction,
    cumulative_success_probability,
    effective_squeezing_from_expectation,
    effective_squeezing_x,
    lcu_state,
    split_paths_mixture,
    squeezed_vacuum,
    stabilizer_ratio,
)

__all__ = [
    "BjerrumGridState",
    "BoseHubbardModel",
    "DisplacedSqueezedEnsemble",
    "EnsembleMixture",
    "GKPFitResult",
    "GridThetaComparison",
    "GridWavefunction",
    "TUTORIAL_INITIAL_OCCUPATION",
    "WignerGrid",
    "compare_grid_to_sparse_theta",
    "cumulative_success_probability",
    "effective_squeezing_from_expectation",
    "effective_squeezing_x",
    "fixed_number_basis",
    "lcu_state",
    "occupation_expectations",
    "sample_sparse_theta_branches",
    "sector_dimension",
    "split_paths_mixture",
    "squeezed_vacuum",
    "stabilizer_ratio",
    "total_number",
    "tutorial_model",
]
