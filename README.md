# qomb

qomb simulates finite-energy oscillator comb states and hybrid qubit–oscillator
circuits. It represents an oscillator comb as a finite sum of displaced
Gaussians with lattice-indexed amplitudes. The reference backend evaluates
supported operations and observables in this representation, with the finite
lattice bounds specified by the caller.

## GKP state preparation

![Four oscillator Wigner functions from the Bjerrum–Andersen–Rabl protocol. The top row shows three-qubit preparation of logical zero and one. The bottom row shows four-qubit preparation of logical zero and a logical superposition.](docs/figures/bjerrum_wigner.png)

The four panels follow Fig. 3 of [Bjerrum, Andersen, and Rabl (2025)](https://arxiv.org/html/2410.22385v3#S2.F3).
They show the oscillator after the ideal controlled-displacement circuit
and after tracing out the qubits. The position-grid calculation uses Eq. (24),
and its reduced state was checked against qomb's hybrid-circuit backend.
All panels share a color scale, with negative Wigner values in blue.

To regenerate the figure after installing qomb, run
[the plotting example](examples/bjerrum_wigner.py) with Matplotlib installed.

```sh
python -m pip install matplotlib
python examples/bjerrum_wigner.py
```

## Install from source

Requires Python 3.10 or later.

```sh
python -m pip install .
```

## Quick start

Prepare a finite-energy Gottesman–Kitaev–Preskill (GKP) qunaught and evaluate
its normalized Weyl characteristic function.

```python
from qomb import PureCombState
from qomb.state import GKPThetaState

qunaught = GKPThetaState.qunaught(beta=0.3, kmax=2)
descriptor: PureCombState = qunaught.descriptor
print(descriptor.kmax)
print(qunaught.characteristic((0.0, 0.0)))
```

Here `kmax` controls the finite lattice sum. Increase it and compare results
when assessing convergence for a particular observable.

For a hybrid circuit, see [the conditional-displacement example](examples/hybrid_conditional_displacement.py).

```sh
python examples/hybrid_conditional_displacement.py
```

## API and conventions

The top-level `qomb` API exports `PureCombState`, `HybridCircuit`,
`HybridProgram`, `ThetaReferenceBackend`, and the associated circuit and query
types. The reference backend reports whether it supports a program and labels
the scope of each result's numerical guarantee. See
[CONVENTIONS.md](CONVENTIONS.md) for phase-space units and ordering.
Native simulation requires NumPy and SciPy. The optional legacy LCG bridge
requires an external adapter.

## Development

```sh
python -m pip install -e '.[dev]'
pytest -q -m 'not slow'
```

## Citation

If you use qomb in research, please cite Ha Nguyen, *qomb: Qubit–Oscillator
Modes and Bits*, using the release metadata in [CITATION.cff](CITATION.cff).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
