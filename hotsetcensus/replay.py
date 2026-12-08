from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Evaluation:
    request_count: int
    hit_count: int
    miss_work: int
    per_owner: tuple[tuple[str, int, int], ...]


def evaluate(entries, residency, requests):
    seen, hits = Counter(), Counter()
    work = defaultdict(int)
    for key, weight in requests:
        if type(weight) is not int or weight < 1:
            raise ValueError('request weight must be positive')
        row = entries[key]
        seen[row.owner] += weight
        if key in residency.rows:
            hits[row.owner] += weight
        else:
            work[row.owner] += weight * row.miss_cost
    owners = tuple((owner, hits[owner], seen[owner]) for owner in sorted(seen))
    return Evaluation(seen.total(), hits.total(), sum(work.values()), owners)
