from bisect import bisect_right
from dataclasses import dataclass
from hashlib import blake2b
from random import Random

from .geometry import finite, name, numerics
from .interval import Intervals


@dataclass(frozen=True, slots=True)
class Sample:
    """A training sample: its target row, embedding and negative draw budget."""

    name: str
    target: str
    vector: tuple[float, ...]
    draws: int = 6

    def __post_init__(self):
        name(self.name, 'sample name')
        name(self.target, 'sample target')
        if not numerics(self.vector):
            raise ValueError('sample embedding must be a nonempty finite vector')
        object.__setattr__(self, 'vector', tuple(float(value) for value in self.vector))
        if type(self.draws) is not int or self.draws < 1:
            raise ValueError('draw count must be a positive integer')


@dataclass(frozen=True, slots=True)
class Draw:
    """A sampled negative together with its expected occurrence count.

    One row may be drawn more than once; each occurrence carries the same
    expected count, so occurrences of a row sum to its expected total.
    """

    key: str
    expected: float

    def __post_init__(self):
        name(self.key, 'negative key')
        object.__setattr__(self, 'expected', finite('expected draw count', self.expected))
        if self.expected <= 0:
            raise ValueError('expected draw count must be positive')


def weights(heat, keys, target):
    """Sampling weight for each non-target row: conservative count plus one."""
    name(target, 'sample target')
    keys = tuple(keys)
    for key in keys:
        name(key, 'row key')
    if target not in keys:
        raise ValueError(f'unknown target row {target!r}')
    counts = Intervals(heat.totals)
    pairs = tuple((key, counts.count(key).lower + 1)
                  for key in sorted(set(keys)) if key != target)
    if not pairs:
        raise ValueError('no non-target rows are available for sampling')
    return pairs


def negatives(heat, keys, sample, seed):
    """Draw ``sample.draws`` negatives with replacement from the non-target rows.

    Weighting uses the conservative window count plus one.  The generator is
    seeded from the sample identity, never from shard order, so resharding does
    not change which rows are drawn.  Duplicate draws are kept.
    """
    if not isinstance(sample, Sample):
        raise ValueError('sampling requires a Sample')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    pairs = weights(heat, keys, sample.target)
    total = sum(weight for _, weight in pairs)
    edges = []
    running = 0
    for _, weight in pairs:
        running += weight
        edges.append(running)
    random = Random(int.from_bytes(
        blake2b(f'{seed}\0{sample.name}\0{sample.target}'.encode('utf-8'),
                digest_size=8, person=b'hotset-neg').digest(), 'big'))
    chosen = []
    for _ in range(sample.draws):
        index = bisect_right(edges, random.randrange(total))
        key, weight = pairs[index]
        chosen.append(Draw(key, sample.draws * weight / total))
    return tuple(chosen)
