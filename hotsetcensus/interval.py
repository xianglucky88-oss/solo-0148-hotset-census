from dataclasses import dataclass

from .counters import point_upper


@dataclass(frozen=True, slots=True)
class Bounds:
    lower: int
    upper: int


class Intervals:
    def __init__(self, tally):
        self._tally = tally
        self._lower = dict(tally.retained)

    def count(self, key):
        lower = self._lower.get(key, 0)
        sketch = point_upper(self._tally.matrix, key, self._tally.shape)
        return Bounds(lower, min(lower + self._tally.loss, sketch))
