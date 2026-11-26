"""Recompute the four ideal-circuit Wigner panels from Bjerrum et al., Fig. 3."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from qomb.hybrid.papers.bjerrum2025 import figure3_cases
from qomb.hybrid.referees.bjerrum_grid import BjerrumGridState

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs/figures/bjerrum_wigner.png"
PANEL_TITLES = (
    r"$|0_L\rangle$" + " target",
    r"$|1_L\rangle$" + " target",
    r"$|0_L\rangle$" + " target",
    r"$(|0_L\rangle + i|1_L\rangle)/\sqrt{2}$" + " target",
)


def plot_wigner(output: Path) -> None:
    q = np.linspace(-10.0, 10.0, 321)
    p = np.linspace(-10.0, 10.0, 321)
    cases = figure3_cases()
    wigners = [
        BjerrumGridState.from_box(case.parameters, half_width=30.0, points=3001)
        .wigner(q, p, y_half_width=28.0, y_points=2801)
        .values
        for case in cases
    ]
    limit = max(float(np.abs(values).max()) for values in wigners)
    norm = mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    figure = Figure(figsize=(8.5, 7.4), facecolor="white", layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    dq, dp = q[1] - q[0], p[1] - p[0]
    extent = (q[0] - dq / 2, q[-1] + dq / 2, p[0] - dp / 2, p[-1] + dp / 2)

    for index, (axis, case, title, values) in enumerate(
        zip(axes.flat, cases, PANEL_TITLES, wigners, strict=True)
    ):
        image = axis.imshow(
            values.T, origin="lower", extent=extent, cmap="RdBu_r", norm=norm,
            interpolation="nearest",
        )
        axis.set(
            title=f"({case.panel[-1]})  {case.parameters.num_qubits} qubits · {title}",
            xlim=(q[0], q[-1]),
            ylim=(p[0], p[-1]),
            xticks=(-10, -5, 0, 5, 10),
            yticks=(-10, -5, 0, 5, 10),
        )
        if index % 2 == 0:
            axis.set_ylabel(r"Momentum quadrature $p$")
        if index >= 2:
            axis.set_xlabel(r"Position quadrature $q$")

    figure.colorbar(image, ax=axes, shrink=0.88, label=r"Wigner function $W(q,p)$")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    plot_wigner(parser.parse_args().output)


if __name__ == "__main__":
    main()
