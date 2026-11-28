"""Run pandapower's native OPF and retain its solved network tables."""
import pandapower as pp
from pandapower.auxiliary import _init_rundcopp_options
from pandapower.pd2ppc import _pd2ppc
from pandapower.pypower.idx_bus import VM
from pandapower.pypower.idx_gen import PG
from pandapower.pypower.opf import opf
from pandapower.pypower.ppoption import ppoption

from ...core.config import PhysicsMode
from ...core.contracts import DispatchDecision, DispatchFailure


def run_opf(net: pp.pandapowerNet, physics_mode: PhysicsMode) -> None:
    (pp.rundcopp if physics_mode == "dc" else pp.runopp)(net, numba=False)
    if not net.OPF_converged:
        raise ValueError("OPF did not converge")


def timed_dc_dispatch(instance):
    """Return the DC numerical dispatch and PYPOWER time on the prepared case.

    Use the same conversion and optimizer options as the pinned pandapower
    rundcopp. Its public wrapper discards the internal solver timer, so call
    the optimizer directly and let the caller independently audit the result.
    """
    net = instance.copy_network()
    _init_rundcopp_options(net, check_connectivity=True, switch_rx_ratio=.5, delta=1e-10, trafo3w_losses="hv")
    _, case = _pd2ppc(net)
    case["bus"][:, VM] = 1.
    result = opf(case, ppoption(VERBOSE=False, PF_DC=True, INIT="flat", OPF_FLOW_LIM=2))
    seconds = float(result["et"])
    if not result["success"]:
        return DispatchFailure("numerical_opf_failed", "Optimal Power Flow did not converge"), seconds
    generation = {}
    for source in instance.generators:
        kind, number = source.asset_id.split(":")
        index = net._pd2ppc_lookups[kind][int(number)]
        generation[source.asset_id] = float(result["gen"][index, PG])
    return DispatchDecision(active_power_mw=generation), seconds
