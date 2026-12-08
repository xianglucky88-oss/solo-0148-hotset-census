from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Footprint:
    sketch_cells: int
    candidate_records: int
    represented_requests: int
    cancelled_per_key: int


def size(tally):
    return Footprint(sum(map(len, tally.matrix)), len(tally.retained), tally.total, tally.loss)
