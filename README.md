# qomb

qomb simulates finite-energy oscillator comb states and hybrid qubit–oscillator
circuits. It represents an oscillator comb as a finite sum of displaced
Gaussians with lattice-indexed amplitudes. The reference backend evaluates
supported operations and observables in this representation, with the finite
lattice bounds specified by the caller.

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
