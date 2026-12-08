from dataclasses import asdict, replace
from itertools import combinations
import json

from hotsetcensus import Collector, Counter, Limits, Policy, Roster, Row, Shape, catalog
from hotsetcensus.exactness import assess
from hotsetcensus.global_dp import Infeasible
from hotsetcensus.interval import Intervals
from hotsetcensus.replay import evaluate
from hotsetcensus.roster import StaleTransfer
from hotsetcensus.stability import turnover
from hotsetcensus.traffic import size


def capture(shape, worker, epoch, requests):
    ingest = Counter(worker, epoch, shape)
    for key, weight in requests:
        ingest.add(key, weight)
    return ingest.seal()


def oracle(heat, entries, limits, active, pinned):
    counts = Intervals(heat.totals)
    keys = tuple(sorted(entries.keys() & (set(dict(heat.totals.retained)) | active.rows | pinned)))
    outcomes = []
    for count in range(len(keys) + 1):
        for chosen in combinations(keys, count):
            picked = set(chosen)
            if not picked >= pinned or any(sum(entries[k].size for k in picked if entries[k].owner == owner) > cap
                                            for owner, cap in limits.capacity.items()):
                continue
            fetched = sum(entries[k].size for k in picked - active.rows)
            if fetched <= limits.transfer:
                score = sum(counts.count(k).lower * entries[k].miss_cost for k in picked) - limits.fetch_cost * fetched
                outcomes.append((-score, fetched, len(chosen), chosen))
    return min(outcomes)


def main():
    shape = Shape(width=9, depth=3, candidates=4)
    workers = ('edge-a', 'edge-b')
    samples = (
        ((('x', 20), ('y', 8), ('q', 1), ('z', 9), ('r', 2), ('w', 8)), (('y', 8), ('w', 10))),
        ((('x', 5), ('q', 16), ('n1', 1), ('n2', 1), ('n3', 1), ('n4', 1)), (('w', 14), ('z', 14), ('y', 5))),
        ((('q', 20), ('z', 16)), (('w', 15), ('q', 12), ('y', 1))),
    )
    census = Collector(Policy(workers, shape, horizon=2, pending_epochs=3))
    packets = [[capture(shape, worker, i, stream) for worker, stream in zip(workers, pair)]
               for i, pair in enumerate(samples)]
    census.submit(packets[1][1])
    assert census.submit(packets[1][0]).watermark == -1
    assert not census.submit(packets[1][0]).added
    census.submit(packets[0][1])
    try:
        census.submit(replace(packets[0][0], total=12345))
    except ValueError:
        pass
    else:
        raise AssertionError('forged summary was accepted')
    assert census.submit(packets[0][0]).published == (0, 1)
    heat = census.read(2)
    observations = tuple(event for pair in samples[:2] for stream in pair for event in stream)
    assert not assess(heat, observations) and heat.totals.loss > 0
    entries = catalog((Row('x', 'a', 5, 5), Row('y', 'a', 3, 4), Row('q', 'a', 2, 3),
                       Row('w', 'b', 3, 5), Row('z', 'b', 2, 5), Row('r', 'b', 4, 1)))
    limits = Limits({'a': 5, 'b': 4}, transfer=7, fetch_cost=1)
    residency = Roster(entries, limits)
    empty = residency.view()
    pinned = {'q'}
    proposal = residency.stage(heat, pinned=pinned)
    expected = oracle(heat, entries, limits, empty, pinned)
    assert (-proposal.benefit, proposal.transferred_bytes, len(proposal.selected), proposal.selected) == expected
    try:
        residency.activate(proposal)
    except ValueError:
        pass
    else:
        raise AssertionError('partial transfer became visible')
    for key in reversed(proposal.fetch):
        residency.acknowledge(proposal, key)
    first = residency.activate(proposal)
    for packet in packets[2]:
        census.submit(packet)
    changed = census.read(2)
    try:
        residency.stage(changed, pinned={'x', 'q'})
    except Infeasible:
        pass
    else:
        raise AssertionError('owner capacity ignored pinned demand')
    revision = residency.stage(changed)
    residency.abort(revision)
    fresh = residency.stage(changed)
    assert fresh == revision
    try:
        residency.activate(revision)
    except StaleTransfer:
        pass
    else:
        raise AssertionError('aborted proposal took over the active roster')
    for key in fresh.fetch:
        residency.acknowledge(fresh, key)
    second = residency.activate(fresh)
    heldout = tuple(event for stream in samples[2] for event in stream)
    assert set(second.rows) == set(fresh.selected) and second.planned_through == 2
    print(json.dumps({'footprint': asdict(size(heat.totals)), 'first': asdict(proposal),
                      'next': asdict(fresh), 'turnover': asdict(turnover(entries, first, second)),
                      'heldout': asdict(evaluate(entries, second, heldout))}, sort_keys=True))


if __name__ == '__main__':
    main()
