"""qomb -- Qubit-Oscillator Modes and Bits.

An exact simulator for hybrid qubit-oscillator circuits. Finite-energy grid
states are carried as a *lattice-theta descriptor* -- their hidden integer
lattice labels stay explicit as tensor indices -- rather than being flattened
into a truncated Fock basis. Gaussian symplectics act as pure parameter
updates; observables are evaluated as finite theta contractions.

Public API
----------
The names re-exported here are the supported, semver-stable surface. Anything
else is reachable by explicit submodule import (``qomb.hybrid.contracts``,
``qomb.native``, ...) and carries no stability promise.

Conventions
-----------
hbar = 1, ``qqpp`` ordering, ``J = [[0, I], [-I, 0]]``. These are enforced
fail-closed at the API boundary; see ``CONVENTIONS.md`` and ``qomb.conventions``,
which is the executable authority.
"""

from __future__ import annotations

__version__ = "0.1.0"

# -- convention contract (the executable authority) -------------------------
from .conventions import (
    HBAR,
    ORDERING,
    VACUUM_VARIANCE,
    symplectic_error,
    symplectic_form,
)

# -- hybrid qubit-oscillator programs ---------------------------------------
from .hybrid import (
    AffineGaussian,
    CapabilityReport,
    Characteristic,
    Guarantee,
    HomodyneDensity,
    HybridBackend,
    HybridCircuit,
    HybridProgram,
    HybridResult,
    ModularHomodyne,
    OpaqueOperation,
    QubitProbabilities,
    QubitUnitary,
    UnsupportedProgramError,
    Wire,
    WireKind,
    ZControlledGaussian,
    mode,
    qubit,
)
from .hybrid.backends.theta_reference import ThetaReferenceBackend

# -- the oscillator state descriptor ----------------------------------------
from .theta.oracle import PureCombState

__all__ = [
    "__version__",
    # conventions
    "HBAR",
    "ORDERING",
    "VACUUM_VARIANCE",
    "symplectic_form",
    "symplectic_error",
    # oscillator state
    "PureCombState",
    # hybrid IR -- wires
    "Wire",
    "WireKind",
    "qubit",
    "mode",
    # hybrid IR -- operations
    "AffineGaussian",
    "QubitUnitary",
    "ZControlledGaussian",
    "OpaqueOperation",
    # hybrid IR -- programs and requests
    "HybridCircuit",
    "HybridProgram",
    "QubitProbabilities",
    "Characteristic",
    "HomodyneDensity",
    "ModularHomodyne",
    # backend protocol
    "HybridBackend",
    "ThetaReferenceBackend",
    "CapabilityReport",
    "Guarantee",
    "HybridResult",
    "UnsupportedProgramError",
]
