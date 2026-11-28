"""Numerical reference for the published linear-cost IEEE-162 DC-OPF."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from ...core.contracts import DispatchDecision, DispatchFailure
from ...core.dc import dc_relation
from ...instance_generation.network import generators, network_fingerprint


class _LinearDCOPF:
    """Solve the full DC constraints with HiGHS; reuse the fixed-network map."""

    def __init__(self, net):
        sources = generators(net)
        self.model_id = network_fingerprint(net)
        self.generator_ids = [source.asset_id for source in sources]
        self.cost = [source.marginal_cost_per_mwh for source in sources]
        self.bounds = [(source.p_min_mw, source.p_max_mw) for source in sources]
        relation = dc_relation(net)
        rated = np.array([limit is not None for limit in relation.branch_limits_mw], dtype=bool)
        self.limits = np.array([limit for limit in relation.branch_limits_mw if limit is not None])
        self.constant = relation.constant[rated]
        self.load_map = relation.m_d[rated]
        flow_map = relation.m_g[rated]
        self.flow_constraints = csc_matrix(np.vstack((flow_map, -flow_map)))
        self.balance = np.ones((1, len(sources)))
        self.balance_constant = relation.balance_constant_mw

    def __call__(self, instance):
        if instance.context.network_fingerprint != self.model_id:
            raise ValueError("Linear DC reference requires the same grid, limits and costs")
        loads = np.asarray(instance.net_load_mw)
        offsets = self.constant - self.load_map @ loads
        result = linprog(self.cost, A_ub=self.flow_constraints, b_ub=np.r_[self.limits - offsets,
                                                                        self.limits + offsets],
                         A_eq=self.balance, b_eq=[loads.sum() + self.balance_constant], bounds=self.bounds,
                         method="highs")
        if not result.success:
            status = "infeasible" if result.status == 2 else "linear_opf_failed"
            return DispatchFailure(status, result.message)
        return DispatchDecision(active_power_mw=dict(zip(self.generator_ids, map(float, result.x), strict=True)))


def linear_reference_solver(net, config):
    """Keep the existing native OPF route for all other reference profiles."""
    if config.benchmark == "case162" and not net.poly_cost.cp2_eur_per_mw2.any():
        return _LinearDCOPF(net)
    return None
