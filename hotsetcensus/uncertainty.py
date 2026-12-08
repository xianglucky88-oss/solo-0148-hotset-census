from dataclasses import dataclass

from .interval import Intervals


@dataclass(frozen=True, slots=True)
class Ambiguity:
    key: str
    lower_value: int
    upper_value: int


def unresolved(heat, entries, limits, residency):
    interval = Intervals(heat.totals)
    rows = []
    for key, row in entries.items():
        if row.size > limits.capacity.get(row.owner, 0):
            continue
        weight = interval.count(key)
        shifted = row.size * limits.fetch_cost if key not in residency.rows else 0
        low = weight.lower * row.miss_cost - shifted
        high = weight.upper * row.miss_cost - shifted
        if low <= 0 < high:
            rows.append(Ambiguity(key, low, high))
    return tuple(sorted(rows, key=lambda entry: (-entry.upper_value, entry.key)))
