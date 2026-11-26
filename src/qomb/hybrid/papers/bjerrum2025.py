"""Ideal benchmark scaffold for Bjerrum--Andersen--Rabl (2025).

Primary source: arXiv:2410.22385v3 / Phys. Rev. A 111, 062613.

The source and the canonical GKPTheta contract both use ``[q,p]=i``.  This
module therefore lowers every oscillator operation directly in canonical
``qqpp`` units.  The dense
``U_v`` transcription follows Fig. 1(b), because the paper does not provide an
algebraic gate list; its small-N amplitudes are therefore a mandatory golden
test rather than an assumed theorem.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..conventions import GKPTHETA_CONVENTION
from ..ir import (
    AffineGaussian,
    HybridCircuit,
    HybridProgram,
    QubitUnitary,
    SourceRef,
    Wire,
    mode,
    qubit,
)
from ..operations import z_quadrature_coupling

PAPER_SOURCE = SourceRef(
    "Bjerrum-Andersen-Rabl",
    detail="arXiv:2410.22385v3; Phys. Rev. A 111, 062613",
    version="v3",
)


@dataclass(frozen=True)
class Bjerrum2025Parameters:
    num_qubits: int
    envelope_width: float
    theta_v: float = 2.6
    phi_v: float = 0.0
    omega_v: float = 0.0
    peak_spacing: float = 2.0 * math.sqrt(math.pi)

    def __post_init__(self) -> None:
        if self.num_qubits < 3:
            raise ValueError("the reviewed Fig. 1(b) U_v transcription currently requires N >= 3.")
        for name in ("envelope_width", "peak_spacing"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        for name in ("theta_v", "phi_v", "omega_v"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite.")

    @property
    def dimension(self) -> int:
        return 1 << self.num_qubits

    @property
    def envelope_kappa(self) -> float:
        return 1.0 / self.envelope_width

    @property
    def fitted_peak_width(self) -> float:
        """Paper's numerical fit ``Delta ~= 3.1 / 2**N``."""

        return 3.1 / self.dimension

    @property
    def fitted_squeezing_db(self) -> float:
        return -20.0 * math.log10(self.fitted_peak_width)


@dataclass(frozen=True)
class Figure3Case:
    panel: str
    parameters: Bjerrum2025Parameters
    target: str


def figure3_cases() -> tuple[Figure3Case, ...]:
    """Return the four ideal Wigner cases in the paper's Fig. 3."""

    w10 = 3.2
    w14 = 10.0 ** (14.0 / 20.0)
    return (
        Figure3Case("3a", Bjerrum2025Parameters(3, w10), "logical-0"),
        Figure3Case("3b", Bjerrum2025Parameters(3, w10, phi_v=math.pi), "logical-1"),
        Figure3Case("3c", Bjerrum2025Parameters(4, w14), "logical-0"),
        Figure3Case(
            "3d",
            Bjerrum2025Parameters(4, w14, phi_v=math.pi / 2.0, omega_v=math.pi / 2.0),
            "(logical-0 + i logical-1)/sqrt(2)",
        ),
    )


def qudit_x_weights(num_qubits: int) -> np.ndarray:
    r"""Weights in ``X_N = sum_n weights[n-1] Z_n``."""

    n = int(num_qubits)
    if n < 1:
        raise ValueError("num_qubits must be positive.")
    return np.array([-(2.0 ** (index - 2)) for index in range(1, n + 1)], dtype=float)


def qudit_x_eigenvalues(num_qubits: int) -> np.ndarray:
    """Ordered spectrum associated with basis ``|j_N,...,j_1>``."""

    n = int(num_qubits)
    if n < 1:
        raise ValueError("num_qubits must be positive.")
    dimension = 1 << n
    return np.arange(dimension, dtype=float) - (dimension - 1) / 2.0


def qudit_x_eigenvalue(bits_j1_to_jn: Iterable[int]) -> float:
    bits = tuple(int(bit) for bit in bits_j1_to_jn)
    if not bits or any(bit not in {0, 1} for bit in bits):
        raise ValueError("bits must be a non-empty sequence of zeros and ones in j1..jN order.")
    return float(sum(bit * (1 << index) for index, bit in enumerate(bits)) - ((1 << len(bits)) - 1) / 2.0)


def centered_qft_matrix(num_qubits: int) -> np.ndarray:
    r"""Return Eq. (10)'s centered QFT in basis order ``|j_N,...,j_1>``."""

    n = int(num_qubits)
    if n < 1:
        raise ValueError("num_qubits must be positive.")
    dimension = 1 << n
    # For k in {-(M-1)/2,...,(M-1)/2}, k-1/2 is the integer range
    # {-M/2,...,M/2-1}.
    frequency = np.arange(dimension, dtype=float) - dimension / 2.0
    return np.exp(2j * np.pi * np.outer(frequency, frequency) / dimension) / np.sqrt(dimension)


def periodic_interpolant(samples: np.ndarray, y: float | np.ndarray) -> np.ndarray:
    r"""Evaluate the paper's band-limited periodic interpolation, Eq. (13)."""

    values = np.asarray(samples, dtype=complex)
    if values.ndim != 1 or values.size < 2 or values.size % 2:
        raise ValueError("samples must be a one-dimensional vector of even length.")
    dimension = values.size
    labels = np.arange(dimension, dtype=float) - (dimension - 1) / 2.0
    frequency = np.arange(dimension, dtype=float) - dimension / 2.0
    fourier = np.exp(-2j * np.pi * np.outer(frequency, labels) / dimension) @ values
    y_array = np.asarray(y, dtype=float)
    flat = y_array.reshape(-1)
    result = (
        np.exp(2j * np.pi * np.outer(flat, frequency) / dimension) @ fourier / dimension
    ).reshape(y_array.shape)
    return result


def _single_qubit_gate(gate: np.ndarray, target: int, num_qubits: int) -> np.ndarray:
    factors = [gate if index == target else np.eye(2) for index in range(num_qubits)]
    out = factors[0]
    for factor in factors[1:]:
        out = np.kron(out, factor)
    return out


def _cnot(control: int, target: int, num_qubits: int) -> np.ndarray:
    dimension = 1 << num_qubits
    out = np.zeros((dimension, dimension), dtype=complex)
    control_shift = num_qubits - 1 - control
    target_shift = num_qubits - 1 - target
    for basis in range(dimension):
        mapped = basis
        if (basis >> control_shift) & 1:
            mapped ^= 1 << target_shift
        out[mapped, basis] = 1.0
    return out


def uv_matrix(parameters: Bjerrum2025Parameters) -> np.ndarray:
    """Transcribe the Fig. 1(b) qubit-state preparation circuit.

    Matrix target order is ``(q_N,...,q_1)``.  The fanout transcription is
    inferred from the drawing and is guarded by small-N amplitude tests.
    """

    n = parameters.num_qubits
    identity = np.eye(1 << n, dtype=complex)
    x_gate = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    h_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)

    def ry(angle: float) -> np.ndarray:
        c = np.cos(angle / 2.0)
        s = np.sin(angle / 2.0)
        return np.array([[c, -s], [s, c]], dtype=complex)

    def rz(angle: float) -> np.ndarray:
        return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])

    def tensor_index(q_index: int) -> int:
        # Matrix basis is |j_N,...,j_1>.
        return n - q_index

    total = identity

    def apply(gate: np.ndarray) -> None:
        nonlocal total
        total = gate @ total

    apply(_single_qubit_gate(ry(parameters.theta_v), tensor_index(1), n))
    for q_index in range(2, n - 1):
        apply(_single_qubit_gate(x_gate, tensor_index(q_index), n))
    apply(_single_qubit_gate(h_gate, tensor_index(n - 1), n))
    apply(_single_qubit_gate(ry(parameters.phi_v), tensor_index(n), n))
    apply(_single_qubit_gate(rz(parameters.omega_v), tensor_index(n), n))
    control = tensor_index(n - 1)
    for q_index in tuple(range(1, n - 1)) + (n,):
        apply(_cnot(control, tensor_index(q_index), n))
    apply(_single_qubit_gate(x_gate, control, n))
    return total


def _paper_wires(num_qubits: int) -> tuple[tuple[Wire, ...], dict[int, Wire], Wire]:
    by_index = {index: qubit(f"q{index}") for index in range(1, num_qubits + 1)}
    ket_order = tuple(by_index[index] for index in range(num_qubits, 0, -1))
    oscillator = mode("osc")
    return ket_order, by_index, oscillator


def build_ideal_program(parameters: Bjerrum2025Parameters) -> HybridProgram:
    """Build the ideal six-step protocol as a canonical lowered program."""

    ket_order, qubits_by_index, oscillator = _paper_wires(parameters.num_qubits)
    # psi_0(q) = exp(-i*pi*q/Pq) C exp(-q^2/(2W^2)).  In canonical
    # q coordinates, the anti-squeezer is diag(W,1/W) and the phase gradient
    # shifts p by -pi/Pq.
    initial_mode = AffineGaussian(
        np.diag([parameters.envelope_width, 1.0 / parameters.envelope_width]),
        np.array([0.0, -math.pi / parameters.peak_spacing]),
        (oscillator,),
        source=SourceRef(PAPER_SOURCE.name, "initial psi_0(q), protocol step 1", PAPER_SOURCE.version),
    )
    prepare_qubits = QubitUnitary(
        uv_matrix(parameters),
        ket_order,
        source=SourceRef(PAPER_SOURCE.name, "U_v transcribed from Fig. 1(b)", PAPER_SOURCE.version),
    )
    qft = centered_qft_matrix(parameters.num_qubits)
    inverse_qft = QubitUnitary(
        qft.conj().T,
        ket_order,
        source=SourceRef(PAPER_SOURCE.name, "centered F_N^dagger, protocol step 3", PAPER_SOURCE.version),
    )
    forward_qft = QubitUnitary(
        qft,
        ket_order,
        source=SourceRef(PAPER_SOURCE.name, "centered F_N, protocol step 5", PAPER_SOURCE.version),
    )

    ui_ops = []
    ud_ops = []
    for index in range(1, parameters.num_qubits + 1):
        binary_weight = 2.0 ** (index - 2)
        # U_I = prod_n exp[-i (2*pi/Pq) 2^(n-2) q Z_n].
        ui_coefficient = -(2.0 * math.pi / parameters.peak_spacing) * binary_weight
        ui_ops.append(
            z_quadrature_coupling(
                qubits_by_index[index],
                oscillator,
                quadrature="q",
                coefficient=ui_coefficient,
                source=SourceRef(PAPER_SOURCE.name, f"U_I q{index} factor", PAPER_SOURCE.version),
            )
        )
        # U_D = prod_n exp[+i (Pq/M) 2^(n-2) p Z_n].
        ud_coefficient = (
            parameters.peak_spacing / parameters.dimension * binary_weight
        )
        ud_ops.append(
            z_quadrature_coupling(
                qubits_by_index[index],
                oscillator,
                quadrature="p",
                coefficient=ud_coefficient,
                source=SourceRef(PAPER_SOURCE.name, f"U_D q{index} factor", PAPER_SOURCE.version),
            )
        )

    circuit = HybridCircuit(
        wires=ket_order + (oscillator,),
        operations=(
            initial_mode,
            prepare_qubits,
            inverse_qft,
            *ui_ops,
            forward_qft,
            *ud_ops,
        ),
        convention=GKPTHETA_CONVENTION,
        name="bjerrum-2025-ideal-gkp-mapping",
        metadata=(
            ("source", "arXiv:2410.22385v3"),
            ("paper_bit_order", "|j_N,...,j_1>"),
            ("source_hbar", 1.0),
            ("target_hbar", 1.0),
            ("fitted_delta", parameters.fitted_peak_width),
        ),
    )
    return HybridProgram(circuit=circuit)
