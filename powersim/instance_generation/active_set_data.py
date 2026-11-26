"""Read signed active-set labels from existing PowerSim DC-OPF datasets."""
from pathlib import Path

import numpy as np

from ..core.active_set import ActiveSet
from ..core.artifacts import read_json


def load_active_set_split(dataset, split):
    dataset = Path(dataset)
    manifest = read_json(dataset / "manifest.json")
    if manifest["configuration"]["simulation"]["physics_mode"] != "dc":
        raise ValueError("Active-set classifiers require a DC dataset")
    if split not in manifest["splits"]:
        raise ValueError(f"Unknown dataset split: {split}")
    with np.load(dataset / "dataset.npz", allow_pickle=False) as arrays:
        x, lower, upper, active, flows = (arrays[f"{split}_{key}"] for key in
                                         ("x", "lower", "upper", "active_branch", "flows"))
    generator_ids, branch_ids = manifest["generator_ids"], manifest["branch_ids"]
    if (x.shape != (len(x), len(manifest["bus_ids"])) or not np.isfinite(x).all()
            or lower.shape != upper.shape or lower.shape != (len(x), len(generator_ids))
            or active.shape != flows.shape or active.shape != (len(x), len(branch_ids))
            or not np.isfinite(flows).all()):
        raise ValueError(f"Incomplete or non-finite active-set labels for {split}")
    labels = [
        ActiveSet(tuple(gid for gid, flag in zip(generator_ids, lo) if flag),
                  tuple(gid for gid, flag in zip(generator_ids, hi) if flag),
                  tuple(bid for bid, flag, flow in zip(branch_ids, ab, p) if flag and flow < 0),
                  tuple(bid for bid, flag, flow in zip(branch_ids, ab, p) if flag and flow >= 0))
        for lo, hi, ab, p in zip(lower, upper, active, flows, strict=True)
    ]
    return manifest, x, labels
