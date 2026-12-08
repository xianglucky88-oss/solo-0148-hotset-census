import json
from random import Random
import sys
from threading import Thread

from hotsetcensus import Collector, Counter, Limits, Policy, Row, Shape, catalog
from hotsetcensus.exactness import assess
from hotsetcensus.residency import Residency
from hotsetcensus.uncertainty import unresolved


def bounds():
    random = Random(671)
    events_written = 0
    for cap in range(1, 9):
        shape = Shape(3, 2, cap)
        workers = ('p0', 'p1', 'p2')
        collector = Collector(Policy(workers, shape, horizon=4))
        expected = []
        for epoch in range(6):
            expected.append([])
            summaries = []
            for worker in workers:
                sampler = Counter(worker, epoch, shape)
                for _ in range(33):
                    event = (str(random.randrange(10)), random.randrange(1, 12))
                    sampler.add(*event)
                    expected[-1].append(event)
                summaries.append(sampler.seal())
            threads = [Thread(target=collector.submit, args=(packet,)) for packet in summaries]
            for worker in threads:
                worker.start()
            for worker in threads:
                worker.join()
            assert collector.watermark == epoch
            for span in range(1, min(epoch + 2, 5)):
                truth = tuple(event for bucket in expected[-span:] for event in bucket)
                assert not assess(collector.read(span), truth)
            events_written += len(expected[-1])
    return {'weighted_records': events_written, 'max_candidate_cap': 8}


def uncertainty():
    shape = Shape(1, 1, 1)
    collector = Collector(Policy(('edge',), shape, horizon=1, pending_epochs=1))
    counter = Counter('edge', 0, shape)
    counter.add('alpha', 5)
    counter.add('beta', 4)
    collector.submit(counter.seal())
    heat = collector.read(1)
    entries = catalog((Row('alpha', 'zone', 1, 2), Row('beta', 'zone', 1, 2)))
    uncertain = unresolved(heat, entries, Limits({'zone': 1}, 1, fetch_cost=2), Residency())
    assert [row.key for row in uncertain] == ['alpha', 'beta']
    assert [(row.lower_value, row.upper_value) for row in uncertain] == [(0, 8), (-2, 6)]
    future = Counter('edge', 1, shape).seal()
    collector.submit(future)
    try:
        collector.submit(counter.seal())
    except ValueError:
        assert collector.watermark == 1 and collector.read(1).totals.total == 0
    else:
        raise AssertionError('retired evidence was accepted again')
    return {'ambiguous': tuple(row.key for row in uncertain), 'retired_epoch': 0}


if __name__ == '__main__':
    workloads = {'bounds': bounds, 'uncertainty': uncertainty}
    print(json.dumps({name: workloads[name]() for name in sys.argv[1:] or workloads}, sort_keys=True))
