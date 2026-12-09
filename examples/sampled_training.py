import json
from random import Random

from hotsetcensus import Collector, Counter, Policy, Row, Shape, catalog
from hotsetcensus.exchange import partition, sharded, train
from hotsetcensus.sampling import Sample, negatives
from hotsetcensus.storage import Cluster, Table


STREAMS = {
    'alpha': (('x', 'y', 'q', 'z'), ('w', 'y', 'r'), ('q', 'w', 'x')),
    'beta': (('x', 'q', 'r'), ('w', 'z', 'y'), ('x', 'z', 'q')),
}

PARTS = {
    'a': {'x': (1.0, 0.2, -0.4), 'y': (-0.5, 1.0, 0.3), 'q': (0.8, -0.6, 0.1)},
    'b': {'w': (0.2, 0.9, 0.4), 'z': (-0.3, 0.1, 1.0), 'r': (0.6, 0.7, -0.9)},
}

TRAIN = (
    Sample('s1', 'x', (1.0, 0.5, -0.25), draws=5),
    Sample('s2', 'w', (-0.5, 1.0, 0.75), draws=5),
    Sample('s3', 'q', (0.25, -0.75, 0.5), draws=5),
)


def window(shape, workers, epochs):
    collector = Collector(Policy(workers, shape, horizon=epochs, pending_epochs=2))
    for epoch in range(epochs):
        for worker in workers:
            sampler = Counter(worker, epoch, shape)
            for key in STREAMS[worker][epoch % len(STREAMS[worker])]:
                sampler.add(key)
            collector.submit(sampler.seal())
    return collector.read(epochs)


def vectors(seed):
    random = Random(seed)
    return {owner: {key: tuple(random.uniform(-1.0, 1.0) for _ in range(3)) for key in rows}
            for owner, rows in PARTS.items()}


def summary(results):
    return [(sample.loss, sample.mean_cross_entropy(), sample.gradient,
             [(key, gradient) for key, _, gradient in sample.gradients]) for sample in results]


def training():
    shape = Shape(5, 2, 6)
    heat = window(shape, ('alpha', 'beta'), 3)
    entries = catalog((Row('x', 'a', 4, 3), Row('y', 'a', 3, 2), Row('q', 'a', 2, 2),
                       Row('w', 'b', 3, 3), Row('z', 'b', 2, 2), Row('r', 'b', 4, 1)))
    keys = tuple(entries)

    drawn = negatives(heat, keys, TRAIN[0], 9)
    assert len(drawn) == TRAIN[0].draws
    assert all(draw.key != TRAIN[0].target for draw in drawn)
    assert drawn == negatives(heat, keys, TRAIN[0], 9)

    central = Table(vectors(41))
    parts = Cluster(vectors(41))
    baseline = train(TRAIN, heat, keys, central, 9)
    mirrored = train(TRAIN, heat, keys, parts, 9)
    assert baseline == mirrored
    assert parts.gradients() == central.gradients()
    assert parts.containers() == central.containers()

    moved = Cluster({'a': {key: vectors(41)['a'][key] for key in ('x', 'y', 'q')},
                     'b': {key: vectors(41)['b'][key] for key in ('w', 'z')},
                     'c': {key: vectors(41)['b'][key] for key in ('r',)}})
    assert summary(train(TRAIN, heat, keys, moved, 9)) == summary(baseline)
    grouping = {'a': {'x', 'y', 'q'}, 'b': {'w', 'z'}, 'c': {'r'}}
    for owner, delivered in moved.containers():
        assert delivered and {key for key, _ in delivered} <= grouping[owner]
    assert moved.gradients() == central.gradients()

    whole = partition(TRAIN, ('whole',))
    left, right = partition(TRAIN, ('left', 'right'))
    assert [sample.name for _, group in whole for sample in group] == sorted(sample.name for sample in TRAIN)
    assert sorted(sample.name for _, group in (left, right) for sample in group) == sorted(
        sample.name for sample in TRAIN)
    split_parts = Cluster(vectors(41))
    grouped = sharded(partition(TRAIN, ('left', 'right')), heat, keys, split_parts, 9)
    ordered = tuple(grouped[index] for index in
                    sorted(range(len(grouped)), key=lambda index: grouped[index].sample))
    assert ordered == baseline
    assert split_parts.gradients() == parts.gradients()

    return {
        'samples': len(TRAIN),
        'draws': [draw.key for draw in drawn],
        'mean_cross_entropy': [round(sample.mean_cross_entropy(), 9) for sample in baseline],
        'rows_updated': sorted({key for sample in baseline for key, _, _ in sample.gradients}),
        'owners': sorted(parts.owners),
    }


if __name__ == '__main__':
    print(json.dumps({'training': training()}, sort_keys=True))
