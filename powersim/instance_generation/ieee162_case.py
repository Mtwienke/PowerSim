"""Lossless DC equivalent of the pinned PGLib IEEE-162-dtc case."""
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from pandapower.converter.pypower import from_ppc
from pandapower.pypower.idx_brch import ANGMAX, ANGMIN, BR_B, BR_R, BR_X, RATE_A, SHIFT, TAP
from pandapower.pypower.idx_bus import BASE_KV


CASE_FILE = "pglib_opf_case162_ieee_dtc.m"
CASE_URL = f"https://github.com/power-grid-lib/pglib-opf/blob/v23.07/{CASE_FILE}"
CASE_SHA256 = "2671de68c1fed8177bedaa3b5425c2588e0958d68bbede94a3f235788aab3052"
QUADRATIC_MARGINAL_PREMIUM = .01


def make_ieee162(branch_limit_scale):
    # Text mode normalizes line endings from Git checkouts with CRLF enabled.
    text = (Path(__file__).parent / "benchmarks" / CASE_FILE).read_text(encoding="ascii")
    if sha256(text.encode("ascii")).hexdigest() != CASE_SHA256:
        raise ValueError("The bundled IEEE-162 source case does not match PGLib v23.07")
    ppc = {"baseMVA": float(re.search(r"mpc\.baseMVA\s*=\s*([^;]+);", text)[1])}
    for name in ("bus", "gen", "branch", "gencost"):
        block = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", text, re.DOTALL)[1]
        rows = [line.split("%", 1)[0].strip().rstrip(";") for line in block.splitlines()]
        ppc[name] = np.array([row.split() for row in rows if row], dtype=float)

    # All source phase shifts are zero. Fold the off-nominal tap into X, then
    # use one common voltage base so the converter keeps every branch as a
    # rated line in its original orientation, including parallel branches.
    branches = ppc["branch"]
    if np.any(branches[:, SHIFT]) or np.any(branches[:, ANGMIN] != -branches[:, ANGMAX]):
        raise ValueError("IEEE-162 DC equivalent requires zero shifts and symmetric angle limits")
    branches[:, BR_X] *= np.where(branches[:, TAP], branches[:, TAP], 1.)
    angle_limit_mw = ppc["baseMVA"] * np.deg2rad(branches[:, ANGMAX]) / branches[:, BR_X]
    branches[:, RATE_A] = np.minimum(branches[:, RATE_A] * branch_limit_scale, angle_limit_mw)
    branches[:, [BR_R, BR_B, TAP]] = 0.
    ppc["bus"][:, BASE_KV] = 100.
    net = from_ppc(ppc, f_hz=60)
    net.name = "IEEE-162-dtc (PGLib v23.07 DC equivalent)"
    net.source_provenance = {
        "source": CASE_URL, "source_sha256": CASE_SHA256, "license": "CC BY 4.0",
        "attribution": "IEEE-162-dtc · Richard D. Christie, University of Washington · PGLib-OPF",
    }
    return net


def apply_quadratic_costs(net):
    """Raise each published marginal cost by 1% at its original maximum output."""
    for cost in net.poly_cost.itertuples():
        p_max = net[cost.et].at[cost.element, "max_p_mw"]
        net.poly_cost.at[cost.Index, "cp2_eur_per_mw2"] = (
            QUADRATIC_MARGINAL_PREMIUM * cost.cp1_eur_per_mw / (2 * p_max)
        )
