"""Recover feasible DC dispatches by evaluating cached equality-constrained QPs."""
import numpy as np
from scipy.linalg import qr

from ...core.active_set import ActiveSet
from ...core.contracts import DispatchDecision, DispatchFailure
from ...core.dc import dc_relation
from ...core.power_flow import BALANCE_TOL_MW, BOUND_TOL_MW
from ...core.problem import OPFInstance
from .classifier import ActiveSetClassifier


class DCDispatchRecovery:
    """Cache one affine generation map per candidate on a fixed network."""

    def __init__(self, instance: OPFInstance):
        if instance.config.physics_mode != "dc":
            raise ValueError("Active-set dispatch recovery requires DC physics")
        net = instance.copy_network()
        if int(net.ext_grid.in_service.sum() + (net.gen.slack & net.gen.in_service).sum()) != 1:
            raise ValueError("Active-set dispatch recovery requires one slack source")
        self.generator_ids = instance.context.controllable_assets
        self.relation = dc_relation(net)
        self.lower = np.array([g.p_min_mw for g in instance.generators])
        self.upper = np.array([g.p_max_mw for g in instance.generators])
        self.quadratic = np.array([g.cost_quadratic for g in instance.generators])
        self.linear = np.array([g.marginal_cost_per_mwh for g in instance.generators])
        if not np.isfinite(self.quadratic).all() or (self.quadratic < 0).any() or not np.isfinite(self.linear).all():
            raise ValueError("Active-set dispatch recovery requires finite, convex generator costs")
        self.limits = np.array([np.inf if limit is None else limit for limit in self.relation.branch_limits_mw])
        self._gen_index = {key: i for i, key in enumerate(self.generator_ids)}
        self._branch_index = {key: i for i, key in enumerate(self.relation.branch_ids)}
        self._maps = {}

    def _compile(self, active: ActiveSet):
        relation = self.relation
        n_gen, n_bus = len(self.generator_ids), relation.m_d.shape[1]
        rows = [np.ones(n_gen)]
        rhs = [np.append(np.ones(n_bus), relation.balance_constant_mw)]
        units = np.eye(n_gen)
        for assets, bounds in ((active.generator_lower, self.lower), (active.generator_upper, self.upper)):
            for key in assets:
                i = self._gen_index[key]
                rows.append(units[i])
                rhs.append(np.append(np.zeros(n_bus), bounds[i]))
        for assets, sign in ((active.branch_lower, -1), (active.branch_upper, 1)):
            for key in assets:
                i = self._branch_index[key]
                if not np.isfinite(self.limits[i]):
                    return None
                rows.append(relation.m_g[i])
                rhs.append(np.append(relation.m_d[i], sign * self.limits[i] - relation.constant[i]))
        a, rhs = np.asarray(rows), np.asarray(rhs)
        # Remove dependent rows for the solve (e.g. both sides of a fixed generator);
        # test all original equalities against each recovered dispatch.
        _, r, pivots = qr(a.T, mode="economic", pivoting=True)
        diagonal = np.abs(r.diagonal())
        rank = np.count_nonzero(diagonal > diagonal[0] * max(a.shape) * np.finfo(float).eps)
        independent = pivots[:rank]
        reduced = a[independent]
        if rank == n_gen:
            # The equalities determine the dispatch, even with a zero Hessian.
            if np.linalg.cond(reduced) > 1e12:
                return None
            return np.linalg.solve(reduced, rhs[independent]), a, rhs

        # With free directions the cost must supply enough curvature for a
        # unique equality-constrained minimizer. Reject singular candidates.
        kkt = np.block([[np.diag(2 * self.quadratic), reduced.T], [reduced, np.zeros((rank, rank))]])
        if np.linalg.cond(kkt) > 1e12:
            return None
        objective = np.column_stack((np.zeros((n_gen, n_bus)), -self.linear))
        mapping = np.linalg.solve(kkt, np.vstack((objective, rhs[independent])))[:n_gen]
        return mapping, a, rhs

    def recover(self, net_load_mw, active: ActiveSet) -> np.ndarray | None:
        """Return a dispatch satisfying the candidate equalities and every inequality."""
        loads = np.asarray(net_load_mw, dtype=float)
        if loads.shape != (self.relation.m_d.shape[1],) or not np.isfinite(loads).all():
            raise ValueError("Expected one finite net load per ordered bus")
        if active not in self._maps:
            try:
                self._maps[active] = self._compile(active)
            except (KeyError, np.linalg.LinAlgError):
                self._maps[active] = None
        compiled = self._maps[active]
        if compiled is None:
            return None
        mapping, a, rhs = compiled
        x = np.append(loads, 1.)
        generation = mapping @ x
        flows = self.relation.m_g @ generation - self.relation.m_d @ loads + self.relation.constant
        if (not np.isfinite(generation).all() or not np.isfinite(flows).all()
                or not np.allclose(a @ generation, rhs @ x, rtol=0, atol=BALANCE_TOL_MW)
                or np.any(generation < self.lower - BOUND_TOL_MW)
                or np.any(generation > self.upper + BOUND_TOL_MW)
                or np.any(np.abs(flows) > self.limits + BOUND_TOL_MW)):
            return None
        return generation

    def dispatch(self, net_load_mw, candidates: tuple[ActiveSet, ...]) -> DispatchDecision | DispatchFailure:
        best, best_cost, best_rank = None, np.inf, None
        for rank, candidate in enumerate(candidates, start=1):
            generation = self.recover(net_load_mw, candidate)
            if generation is None:
                continue
            # Cost constants are identical for each candidate.
            cost = self.quadratic @ generation**2 + self.linear @ generation
            if cost < best_cost:
                best, best_cost, best_rank = generation, cost, rank
        if best is None:
            return DispatchFailure("no_feasible_candidate", f"None of {len(candidates)} candidate active sets recovered")
        return DispatchDecision(active_power_mw=dict(zip(self.generator_ids, map(float, best), strict=True)),
                                diagnostics=(f"Selected active-set candidate {best_rank} of {len(candidates)}",))


class KhazaeiSolver:
    """PowerSim solver callable: rank active sets, recover, and choose by objective."""

    def __init__(self, classifier: ActiveSetClassifier, instance: OPFInstance, *, top_k=15):
        classifier.check_instance(instance)
        self.classifier = classifier
        self.top_k = top_k
        self.recovery = DCDispatchRecovery(instance)
        if classifier.branch_ids != self.recovery.relation.branch_ids:
            raise ValueError("The classifier requires the same branch ordering")

    def __call__(self, instance: OPFInstance) -> DispatchDecision | DispatchFailure:
        candidates = self.classifier.predict(instance, top_k=self.top_k)
        return self.recovery.dispatch(instance.net_load_mw, candidates)
