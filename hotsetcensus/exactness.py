from collections import Counter

from .interval import Intervals


def assess(heat, events):
    actual = Counter()
    for key, count in events:
        if type(count) is not int or count < 1:
            raise ValueError('oracle expects weighted positive accesses')
        actual[key] += count
    if actual.total() != heat.totals.total:
        raise ValueError('oracle total disagrees with the observed window')
    bounds = Intervals(heat.totals)
    rows = tuple((key, actual[key], bounds.count(key))
                 for key in sorted(actual.keys() | dict(heat.totals.retained).keys()))
    return tuple(row for row in rows if not row[2].lower <= row[1] <= row[2].upper)
