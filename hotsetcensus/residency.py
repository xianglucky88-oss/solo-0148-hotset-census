from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Residency:
    generation: int = 0
    rows: frozenset[str] = frozenset()
    planned_through: int = -1
