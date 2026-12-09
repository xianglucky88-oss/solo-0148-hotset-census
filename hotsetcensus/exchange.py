from hashlib import blake2b

from .objective import Trace, coefficients, learn
from .sampling import Sample, negatives
from .storage import Cluster, Table


def home(value, shards):
    """Shard index for a sample name, independent of shard count and order."""
    digest = int.from_bytes(blake2b(value.encode('utf-8'), digest_size=8,
                                   person=b'hotset-shard').digest(), 'big')
    return digest % len(shards)


def partition(samples, shards):
    """Group samples into shards by a stable hash of the sample name.

    The grouping depends only on sample identity and the sorted shard names, so
    resharding changes only *where* each sample runs, never which negatives it
    draws or which rows it scores.
    """
    shards = tuple(sorted(shards))
    if not shards or any(not isinstance(shard, str) or not shard for shard in shards):
        raise ValueError('partitioning needs at least one named shard')
    if tuple(sorted(set(shards))) != shards:
        raise ValueError('shard names must be sorted and unique')
    groups = {shard: [] for shard in shards}
    for sample in samples:
        if not isinstance(sample, Sample):
            raise ValueError('partitioning requires Sample records')
        groups[shards[home(sample.name, shards)]].append(sample)
    return tuple((shard, tuple(groups[shard])) for shard in shards)


def train(samples, heat, keys, rows, seed):
    """Score every sample against the shared window and settle all gradients.

    Must be given the centralised :class:`Table` or a :class:`Cluster`.  Both
    draw the same negatives from the same window, score by inner products where
    the row vectors live, and settle each row's gradient at that row's owner, so
    ``train`` returns the same results for either layout.
    """
    if not isinstance(rows, (Cluster, Table)):
        raise ValueError('training requires a row cluster or table')
    if not isinstance(samples, tuple):
        samples = tuple(samples)
    return _run(samples, heat, keys, rows, seed)


def sharded(partitioned, heat, keys, rows, seed):
    """Run each shard's sample group and merge the results.

    Samples are processed shard by shard, but the negatives come from the one
    shared window and the gradients settle on the row owners, so the merged
    results equal a centralised run over the same samples.
    """
    if not isinstance(rows, (Cluster, Table)):
        raise ValueError('training requires a row cluster or table')
    results = []
    for shard, group in partitioned:
        if not isinstance(shard, str) or not shard or not isinstance(group, tuple):
            raise ValueError('partition must map shard names to sample tuples')
        results.extend(_run(group, heat, keys, rows, seed))
    return tuple(results)


def _run(samples, heat, keys, rows, seed):
    results = []
    for sample in samples:
        if not isinstance(sample, Sample):
            raise ValueError('training requires Sample records')
        draws = negatives(heat, keys, sample, seed)
        touched = tuple({sample.target} | {draw.key for draw in draws})
        homes = {key: rows.owner_of(key) for key in touched}
        scores = rows.dots(sample.vector, touched)
        trace = Trace(sample, draws, scores[sample.target],
                      tuple(scores[draw.key] for draw in draws))
        exposure = rows.apply(sample.vector, delivered(trace, homes))
        gradient = tuple(sum(parts) for parts in zip(*exposure, strict=True))
        results.append(learn(trace, homes, gradient))
    return tuple(results)


def delivered(trace, homes):
    """The ``(sample, row, coefficient)`` entries handed to the row owners."""
    positive, negative = coefficients(trace)
    entries = [(trace.sample.name, trace.sample.target, positive)]
    for draw, coefficient in zip(trace.draws, negative, strict=True):
        entries.append((trace.sample.name, draw.key, coefficient))
    for _, key, _ in entries:
        if key not in homes:
            raise ValueError(f'no owner holds row {key!r}')
    return tuple(entries)
