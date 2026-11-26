"""Binding DC-OPF inequalities identified by stable network asset IDs."""
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True, order=True)
class ActiveSet:
    """The balance equality is implicit; branch bounds use from-end MW."""

    generator_lower: tuple[str, ...] = ()
    generator_upper: tuple[str, ...] = ()
    branch_lower: tuple[str, ...] = ()
    branch_upper: tuple[str, ...] = ()

    def __post_init__(self):
        for field in fields(self):
            ids = getattr(self, field.name)
            if not isinstance(ids, (tuple, list)) or not all(isinstance(key, str) and key for key in ids):
                raise ValueError(f"{field.name} must be a list or tuple of asset IDs")
            object.__setattr__(self, field.name, tuple(sorted(set(ids))))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_masks(cls, generator_ids, lower, upper, branch_ids, binding, flows):
        return cls(
            tuple(key for key, active in zip(generator_ids, lower, strict=True) if active),
            tuple(key for key, active in zip(generator_ids, upper, strict=True) if active),
            tuple(key for key, active, flow in zip(branch_ids, binding, flows, strict=True) if active and flow < 0),
            tuple(key for key, active, flow in zip(branch_ids, binding, flows, strict=True) if active and flow >= 0),
        )
