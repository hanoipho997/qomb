"""Small CPU correctness backend for coherent qubit-indexed theta states."""

from __future__ import annotations

from typing import Any

from ...wrapped_marginals import wrapped_marginal_from_characteristic
from ..contracts import (
    Availability,
    BackendProfile,
    ExecutionPolicy,
    Guarantee,
    HybridResult,
    OperationCapability,
    UnsupportedProgramError,
)
from ..ir import (
    AffineGaussian,
    Characteristic,
    HomodyneDensity,
    HybridProgram,
    ModularHomodyne,
    QubitProbabilities,
    QubitUnitary,
    ZControlledGaussian,
)
from ..states import SparseThetaKet, SparseThetaLimits


class ThetaReferenceBackend:
    """CPU correctness backend for sparse qubits and pure-theta components."""

    name = "qomb.theta-reference"

    def __init__(self, *, limits: SparseThetaLimits | None = None) -> None:
        self.limits = limits or SparseThetaLimits()
        self.profile = BackendProfile(
            name=self.name,
            capabilities=(
                OperationCapability(
                    "affine_gaussian",
                    Guarantee.EXACT,
                    Availability.AVAILABLE,
                    "native GKPTheta Gaussian descriptor update",
                ),
                OperationCapability(
                    "qubit_unitary",
                    Guarantee.EXACT,
                    Availability.AVAILABLE,
                    "exact sparse computational-basis mixing of theta superpositions",
                ),
                OperationCapability(
                    "z_controlled_gaussian",
                    Guarantee.EXACT,
                    Availability.AVAILABLE,
                    "exact product-Z branch selection and native Gaussian descriptor update",
                ),
            ),
        )

    def capabilities(self, program: HybridProgram, policy: ExecutionPolicy | None = None):
        return self.profile.analyze(program, policy)

    def execute(
        self,
        program: HybridProgram,
        policy: ExecutionPolicy | None = None,
    ) -> HybridResult:
        """Execute ``program`` from the implicit vacuum initial state."""

        return self._run(program, policy, initial=None)

    def execute_from_state(
        self,
        program: HybridProgram,
        initial: SparseThetaKet,
        policy: ExecutionPolicy | None = None,
    ) -> HybridResult:
        """Execute ``program`` from an explicit initial joint state.

        The typed entry point for finite-energy input such as a logical GKP
        mode.  ``initial`` is validated against the circuit's qubit/mode wire
        order and dimensions and then copied, so this call never mutates the
        caller's state and never aliases it into the result.  The
        protocol-level :meth:`execute` keeps its vacuum default.
        """

        if not isinstance(initial, SparseThetaKet):
            raise TypeError(
                f"execute_from_state needs a SparseThetaKet, got {type(initial).__name__}."
            )
        return self._run(program, policy, initial=initial)

    def _validated_initial(self, initial: SparseThetaKet, circuit) -> SparseThetaKet:
        """Return a validated, independent copy of an injected initial state."""

        modes = circuit.modes
        if tuple(initial.modes) != tuple(modes):
            raise ValueError(
                "initial-state mode wires must match the circuit's mode wires in order; "
                f"got {tuple(w.label for w in initial.modes)} "
                f"vs {tuple(w.label for w in modes)}."
            )
        if initial.num_qubits != len(circuit.qubits):
            raise ValueError(
                f"initial state has {initial.num_qubits} qubits but the circuit declares "
                f"{len(circuit.qubits)}."
            )
        if initial.qubit_wires is not None and tuple(initial.qubit_wires) != tuple(circuit.qubits):
            raise ValueError(
                "initial-state qubit wires must match the circuit's qubit wires in order; "
                f"got {tuple(w.label for w in initial.qubit_wires)} "
                f"vs {tuple(w.label for w in circuit.qubits)}."
            )
        return SparseThetaKet(
            initial.num_qubits,
            initial.modes,
            initial.branches,
            self.limits,
            qubit_wires=circuit.qubits,
        )

    def _run(
        self,
        program: HybridProgram,
        policy: ExecutionPolicy | None,
        *,
        initial: SparseThetaKet | None,
    ) -> HybridResult:
        report = self.capabilities(program, policy)
        if not report.executable:
            raise UnsupportedProgramError(report)
        circuit = program.circuit
        modes = circuit.modes
        if not modes:
            raise ValueError("theta reference execution needs at least one mode.")
        mode_indices = {wire: index for index, wire in enumerate(modes)}
        if initial is None:
            state = SparseThetaKet.vacuum(
                len(circuit.qubits),
                modes,
                limits=self.limits,
                qubit_wires=circuit.qubits,
            )
            initial_state_source = "vacuum"
        else:
            state = self._validated_initial(initial, circuit)
            initial_state_source = "injected"
        for op in circuit.operations:
            if isinstance(op, AffineGaussian):
                state.apply_affine_gaussian(op)
            elif isinstance(op, QubitUnitary):
                state.apply_qubit_unitary(op)
            elif isinstance(op, ZControlledGaussian):
                state.apply_z_controlled_gaussian(op)
            else:  # pragma: no cover - capability analysis must reject opaque operations
                raise AssertionError("capability report allowed an unsupported operation.")

        values: list[Any] = []
        request_diagnostics: list[dict[str, Any]] = []
        for request_index, request in enumerate(program.requests):
            if isinstance(request, Characteristic):
                if tuple(request.targets) != modes:
                    raise NotImplementedError("the scaffold characteristic request currently requires all modes.")
                values.append(state.characteristic(request.beta_qqpp))
                request_diagnostics.append(
                    {
                        "index": request_index,
                        "request": "characteristic",
                        "targets": tuple(wire.label for wire in request.targets),
                    }
                )
            elif isinstance(request, HomodyneDensity):
                density, stats = state.quadrature_marginal(
                    mode_indices[request.target],
                    request.points,
                    angle=request.angle,
                    return_stats=True,
                )
                values.append(density)
                request_diagnostics.append(
                    {
                        "index": request_index,
                        "request": "homodyne_density",
                        "target": request.target.label,
                        **stats,
                    }
                )
            elif isinstance(request, QubitProbabilities):
                values.append(state.qubit_probabilities(request.targets))
                request_diagnostics.append(
                    {
                        "index": request_index,
                        "request": "qubit_probabilities",
                        "targets": tuple(wire.label for wire in request.targets),
                    }
                )
            elif isinstance(request, ModularHomodyne):
                harmonic_count = 2 * int(request.harmonic_cutoff) + 1
                pair_contractions = int(state.telemetry[-1].pair_contractions)
                work_units = (
                    pair_contractions * harmonic_count
                    + int(request.grid_points) * harmonic_count
                )
                state.preflight_query(
                    "modular_homodyne",
                    points=int(request.grid_points),
                    work_units=work_units,
                )
                wrapped = wrapped_marginal_from_characteristic(
                    state,
                    angle=request.angle,
                    mode=mode_indices[request.target],
                    nF=int(request.harmonic_cutoff),
                    grid_n=int(request.grid_points),
                    period=float(request.period),
                    backend=None,
                    normalize_characteristic=True,
                    normalize_density=True,
                    clip_negative=False,
                    label="hybrid-modular-homodyne",
                )
                values.append(wrapped)
                request_diagnostics.append(
                    {
                        "index": request_index,
                        "request": "modular_homodyne",
                        "target": request.target.label,
                        "query_work_units": int(work_units),
                        **wrapped.stats,
                    }
                )
            else:  # pragma: no cover - defensive for future request variants
                raise TypeError(f"unknown request type {type(request).__name__}.")
        return HybridResult(
            backend=self.name,
            values=tuple(values),
            certificate={
                # This label covers the *operations* executed above, which are
                # exact descriptor updates.  It does not extend to any
                # finite-grid request; those carry their own per-request
                # guarantee (see qomb.hybrid.observables.wigner).
                "guarantee": "exact",
                "guarantee_scope": "operations",
                "representation": "sparse-qubit-indexed-theta-superposition",
                "no_approximate_pruning": True,
                "initial_state": initial_state_source,
                "request_diagnostics": tuple(request_diagnostics),
            },
            cost={
                "num_modes": len(modes),
                "num_qubits": len(circuit.qubits),
                "num_affine_operations": sum(isinstance(op, AffineGaussian) for op in circuit.operations),
                **state.telemetry[-1].as_dict(),
            },
            final_state=state,
        )
