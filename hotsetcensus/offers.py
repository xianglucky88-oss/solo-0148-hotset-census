from collections import defaultdict
from dataclasses import dataclass

from .interval import Intervals


@dataclass(frozen=True, slots=True)
class Offer:
    key: str
    bytes: int
    transfer: int
    benefit: int
    required: bool


def gather(heat, entries, limits, resident, pinned):
    candidates = set(key for key, _ in heat.totals.retained) | pinned | resident
    counts = Intervals(heat.totals)
    offers = defaultdict(list)
    for key in sorted(candidates & entries.keys()):
        row = entries[key]
        if row.owner not in limits.capacity:
            if key in pinned:
                raise ValueError(f'no configured capacity for pinned row {key!r}')
            continue
        read = 0 if key in resident else row.size
        score = counts.count(key).lower * row.miss_cost - read * limits.fetch_cost
        offers[row.owner].append(Offer(key, row.size, read, score, key in pinned))
    return offers
