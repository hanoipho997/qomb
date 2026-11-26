"""Source-anchored benchmark circuit builders."""

from .bjerrum2025 import (
    Bjerrum2025Parameters,
    build_ideal_program,
    centered_qft_matrix,
    figure3_cases,
    periodic_interpolant,
    qudit_x_eigenvalues,
    qudit_x_weights,
    uv_matrix,
)

__all__ = [
    "Bjerrum2025Parameters",
    "build_ideal_program",
    "centered_qft_matrix",
    "figure3_cases",
    "periodic_interpolant",
    "qudit_x_eigenvalues",
    "qudit_x_weights",
    "uv_matrix",
]
