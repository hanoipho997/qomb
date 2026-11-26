"""Self-contained finite factor-graph theta contraction planner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class ThetaPlanner:
    """Exact finite pairwise factor-graph theta planner.

    Variables have finite domains.  A contraction represents

    ``sum_x exp(const + sum_i unary_i[x_i] + sum_ij pair_ij[x_i,x_j])``.
    """

    const: complex
    unary_logs: list[np.ndarray]
    pair_logs: dict[tuple[int, int], np.ndarray]
    backend_name: str = "qomb-native-planner-exact"

    @property
    def num_variables(self) -> int:
        return len(self.unary_logs)

    @property
    def domain_sizes(self) -> list[int]:
        return [int(len(values)) for values in self.unary_logs]

    def implicit_terms(self) -> int:
        total = 1
        for size in self.domain_sizes:
            total *= size
        return int(total)

    def base_stats(self) -> dict:
        return {
            "backend": self.backend_name,
            "num_variables": int(self.num_variables),
            "num_edges": int(len(self.pair_logs)),
            "domain_sizes": [int(size) for size in self.domain_sizes],
            "implicit_terms": self.implicit_terms(),
        }

    def elimination_order(self) -> tuple[list[int], dict]:
        n = self.num_variables
        domain_sizes = self.domain_sizes
        adj = {i: set() for i in range(n)}
        for i, j in self.pair_logs:
            adj[i].add(j)
            adj[j].add(i)
        remaining = set(range(n))
        order: list[int] = []
        max_width = 0
        max_frontier = 1
        fill_edges = 0
        while remaining:
            candidates = []
            for v in remaining:
                nbrs = sorted(adj[v] & remaining)
                missing = sum(
                    1
                    for apos, a in enumerate(nbrs)
                    for b in nbrs[apos + 1 :]
                    if b not in adj[a]
                )
                frontier = domain_sizes[v]
                for u in nbrs:
                    frontier *= domain_sizes[u]
                candidates.append((missing, frontier, len(nbrs), v, nbrs))
            missing, frontier, width, v, nbrs = min(candidates)
            order.append(v)
            max_width = max(max_width, int(width))
            max_frontier = max(max_frontier, int(frontier))
            fill_edges += int(missing)
            for apos, a in enumerate(nbrs):
                for b in nbrs[apos + 1 :]:
                    adj[a].add(b)
                    adj[b].add(a)
            remaining.remove(v)
            for u in adj:
                adj[u].discard(v)
        return order, {
            "elimination_order": [int(v) for v in order],
            "elimination_treewidth": int(max_width),
            "elimination_max_frontier": int(max_frontier),
            "elimination_fill_edges": int(fill_edges),
        }

    @staticmethod
    def _broadcast(values: np.ndarray, scope: tuple[int, ...], target_scope: tuple[int, ...], domain_sizes: list[int]) -> np.ndarray:
        shape = [domain_sizes[var] if var in scope else 1 for var in target_scope]
        return np.asarray(values).reshape(shape)

    def contract_logZ(self, order: Iterable[int] | None = None, order_stats: dict | None = None) -> tuple[complex, dict]:
        domain_sizes = self.domain_sizes
        if order is None:
            order, order_stats = self.elimination_order()
        else:
            order = [int(v) for v in order]
            order_stats = dict(order_stats or {})
            order_stats["elimination_order"] = order

        factors: list[tuple[tuple[int, ...], np.ndarray]] = []
        log_scale = 0.0
        max_intermediate = 1
        for i, log_unary in enumerate(self.unary_logs):
            scale = float(np.max(log_unary.real))
            factors.append(((i,), np.exp(log_unary - scale)))
            log_scale += scale
        for (i, j), log_pair in self.pair_logs.items():
            scale = float(np.max(log_pair.real))
            factors.append(((i, j), np.exp(log_pair - scale)))
            log_scale += scale

        for variable in order:
            involved = [(scope, values) for scope, values in factors if variable in scope]
            factors = [(scope, values) for scope, values in factors if variable not in scope]
            if not involved:
                continue
            union_scope = tuple(sorted(set().union(*(scope for scope, _values in involved))))
            tensor = np.ones([domain_sizes[v] for v in union_scope], dtype=complex)
            for scope, values in involved:
                tensor *= self._broadcast(values, scope, union_scope, domain_sizes)
            max_intermediate = max(max_intermediate, int(tensor.size))
            axis = union_scope.index(variable)
            reduced = np.sum(tensor, axis=axis)
            new_scope = tuple(v for v in union_scope if v != variable)
            scale = float(np.max(np.abs(reduced))) if np.size(reduced) else 0.0
            if scale == 0.0 or not np.isfinite(scale):
                return -np.inf + 0.0j, {
                    **self.base_stats(),
                    **order_stats,
                    "theta_max_intermediate": int(max_intermediate),
                }
            factors.append((new_scope, reduced / scale))
            log_scale += float(np.log(scale))

        scaled_sum = 1.0 + 0.0j
        for scope, values in factors:
            scaled_sum *= np.sum(values) if scope else complex(np.asarray(values).reshape(()))
        if scaled_sum == 0:
            return -np.inf + 0.0j, {
                **self.base_stats(),
                **order_stats,
                "theta_max_intermediate": int(max_intermediate),
            }
        return (
            self.const + log_scale + np.log(abs(scaled_sum)) + 1j * np.angle(scaled_sum),
            {
                **self.base_stats(),
                **order_stats,
                "theta_max_intermediate": int(max_intermediate),
            },
        )

    def log_weight(self, assignment: tuple[int, ...]) -> complex:
        if len(assignment) != self.num_variables:
            raise ValueError("assignment rank mismatch")
        total = complex(self.const)
        for i, value in enumerate(assignment):
            total += self.unary_logs[i][int(value)]
        for (i, j), matrix in self.pair_logs.items():
            total += matrix[int(assignment[i]), int(assignment[j])]
        return total

    def sample_ffbs(self, rng: np.random.Generator) -> tuple[int, ...]:
        """Exact sample for positive real finite graphs via conditional logZ."""

        if any(np.max(np.abs(values.imag)) > 1e-12 for values in self.unary_logs):
            raise ValueError("FFBS sampler requires real nonnegative factor weights.")
        if any(np.max(np.abs(values.imag)) > 1e-12 for values in self.pair_logs.values()):
            raise ValueError("FFBS sampler requires real nonnegative factor weights.")
        assignment: list[int | None] = [None] * self.num_variables
        for variable in range(self.num_variables):
            log_probs = []
            for value in range(self.domain_sizes[variable]):
                trial = list(assignment)
                trial[variable] = value
                terms = []
                remaining = [
                    range(self.domain_sizes[i]) if trial[i] is None else [int(trial[i])]
                    for i in range(self.num_variables)
                ]
                for full in product(*remaining):
                    terms.append(self.log_weight(tuple(int(x) for x in full)).real)
                log_probs.append(float(np.logaddexp.reduce(terms)))
            log_probs_arr = np.asarray(log_probs, dtype=float)
            probs = np.exp(log_probs_arr - np.max(log_probs_arr))
            probs /= np.sum(probs)
            assignment[variable] = int(rng.choice(self.domain_sizes[variable], p=probs))
        return tuple(int(x) for x in assignment)
