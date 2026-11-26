"""Algorithm builders over the phase-space ISA.

Generic constructions -- LCU and Abelian hybrid QSP -- built from ordinary ISA
constructors.  Paper-specific reproductions live in ``qomb.hybrid.papers``.

Imported as a subpackage rather than re-exported from the lightweight
``qomb.hybrid`` facade, following the ``papers``/``referees``/``backends``
precedent, because these modules pull in ``backends`` and ``referees``.
"""

from .lcu import (
    DisplacementLCU,
    LCUResult,
    LCUTerm,
    build_lcu_circuit,
    build_prepare,
    build_select,
    build_unprepare,
    run_lcu,
)
from .qsp import (
    AbelianQSP,
    QSPResult,
    build_qsp_circuit,
    build_qsp_operations,
    outcome_ket,
    rotation_matrix,
    run_qsp,
)

__all__ = [
    "AbelianQSP",
    "DisplacementLCU",
    "LCUResult",
    "LCUTerm",
    "QSPResult",
    "build_lcu_circuit",
    "build_prepare",
    "build_qsp_circuit",
    "build_qsp_operations",
    "build_select",
    "build_unprepare",
    "outcome_ket",
    "rotation_matrix",
    "run_lcu",
    "run_qsp",
]
