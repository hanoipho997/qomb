"""A minimal hybrid qubit-oscillator circuit.

One qubit ancilla, one oscillator mode, and a qubit-Z-controlled displacement --
the conditional-displacement primitive that GKP stabilisation is built from.

The point of the example is what does *not* happen: no Fock cutoff is ever
chosen. The oscillator is carried as a lattice-theta descriptor, the qubit
control opens a qubit-indexed branch of that descriptor, and the backend
reports the guarantee it actually met.

Run:  python examples/hybrid_conditional_displacement.py
"""

from __future__ import annotations

import numpy as np

from qomb import HybridCircuit, HybridProgram, ThetaReferenceBackend, mode, qubit
from qomb.hybrid import Characteristic
from qomb.hybrid.operations import hadamard, squeeze, z_conditioned_displacement


def main() -> None:
    ancilla = qubit("ancilla")
    osc = mode("cavity")

    circuit = HybridCircuit(
        (ancilla, osc),
        (
            hadamard(ancilla),                            # put the ancilla in |+>
            squeeze(osc, 0.3),                            # Gaussian: a parameter update
            z_conditioned_displacement(ancilla, osc, 1.0),  # the hybrid seam
        ),
    )

    program = HybridProgram(circuit, (Characteristic((osc,), (0.0, 0.0)),))
    backend = ThetaReferenceBackend()

    report = backend.capabilities(program)
    print(f"backend       : {backend.profile.name}")
    print(f"executable    : {report.executable}")
    if not report.executable:
        print(f"first blocker : {report.first_blocker}")
        return

    result = backend.execute(program)
    chi = result.values[0]

    print(f"chi(0,0)      : {chi.real:.12f}{chi.imag:+.12f}j   (= norm, should be 1)")
    print(f"modes         : {result.final_state.num_modes}")
    print(f"cost          : {dict(result.cost)}")
    print(f"certificate   : {result.certificate}")

    assert np.isclose(chi, 1.0 + 0.0j, atol=1e-12), "norm must be preserved"
    print("\nOK - exact, no Fock cutoff was chosen anywhere.")


if __name__ == "__main__":
    main()
