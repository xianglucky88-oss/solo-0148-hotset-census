"""嵌入袋训练与缓存换代并行的端到端示例。

核对点：
1. 各工作端从本端副本拿到样本的加权平均向量；
2. 用上游梯度和步长对共享行表做整批更新，数值与同一版行表上的集中训练逐位一致；
3. 缓存切换期间旧副本仍可服务本轮查表，切换后新一轮命中读到刚更新的值；
4. 访问回放仍能报告命中与取数开销。
"""
from dataclasses import asdict
import json

from hotsetcensus import (Collector, Counter, EmbeddingBag, Limits, Policy, Replica, Roster,
                          Row, Sample, Shape, SharedTable, aggregate_terms, catalog,
                          centralized_round, distributed_round)
from hotsetcensus.replay import evaluate

UPSTREAM = ((0.5, -0.25, 1.0, 0.0), (-1.0, 0.5, 0.25, 0.75), (0.25, 0.25, -0.5, 0.5))
UPSTREAM_NEXT = ((0.3, -0.1, 0.8, 0.2), (0.0, 0.4, -0.6, 0.1), (-0.2, 0.2, 0.2, -0.3))


def to_samples(stream, upstream):
    return tuple(Sample(EmbeddingBag(tuple(key for key, _ in bag),
                                     tuple(float(weight) for _, weight in bag)), grad)
                 for bag, grad in zip(stream, upstream, strict=True))


def main():
    shape = Shape(width=9, depth=3, candidates=6)
    workers = ('edge-a', 'edge-b')
    # 三个纪元、每个工作端的嵌入袋访问（袋 = 成员行 + 权重），用于热度采集与训练。
    streams = (
        (
            ((('x', 2), ('y', 1)), (('q', 3),), (('z', 1), ('w', 1))),
            ((('y', 2), ('w', 1)), (('x', 1), ('q', 1)), (('z', 4),)),
        ),
        (
            ((('q', 2), ('x', 1)), (('y', 3),), (('z', 1), ('r', 2))),
            ((('w', 2), ('z', 1)), (('q', 1),), (('x', 2), ('y', 1))),
        ),
        (
            ((('x', 3), ('q', 1)), (('w', 2),), (('y', 1), ('z', 2))),
            ((('q', 2), ('r', 1)), (('z', 3),), (('x', 1), ('w', 1))),
        ),
    )
    collector = Collector(Policy(workers, shape, horizon=2, pending_epochs=3))

    def submit_epoch(epoch):
        for worker, stream in zip(workers, streams[epoch], strict=True):
            counter = Counter(worker, epoch, shape)
            for bag in stream:
                for key, weight in bag:
                    counter.add(key, weight)
            collector.submit(counter.seal())

    submit_epoch(0)
    submit_epoch(1)

    entries = catalog((Row('x', 'a', 5, 5), Row('y', 'a', 3, 4), Row('q', 'a', 2, 3),
                       Row('w', 'b', 3, 5), Row('z', 'b', 2, 5), Row('r', 'b', 4, 1)))
    limits = Limits({'a': 8, 'b': 6}, transfer=8, fetch_cost=1)
    roster = Roster(entries, limits)
    table = SharedTable.random(tuple(entries.keys()), dim=4, seed=20261209)
    step = 0.25

    # 前两个纪元的窗口规划并激活首轮布局。
    proposal = roster.stage(collector.read(2))
    for key in proposal.fetch:
        roster.acknowledge(proposal, key)
    first_layout = roster.activate(proposal)

    round_one = tuple(to_samples(stream, UPSTREAM) for stream in streams[0])

    # 集中训练参照：在更新前的同一版行表上跑同一批样本。
    reference = SharedTable((key, table.get(key)) for key in entries)
    assert reference.version == 0
    flat_one = tuple(sample for batch in round_one for sample in batch)
    ref_version, ref_updates = centralized_round(reference, flat_one, step=step)

    replicas = [Replica(table, roster.view(), entries) for _ in workers]
    # 工作端先拿到本端样本的加权平均向量，再由同一轮查表反传基础梯度项。
    averaged = []
    terms = []
    for i, batch in enumerate(round_one):
        replica = replicas[i]
        averaged.append(tuple(replica.forward(sample.bag) for sample in batch))
        terms.extend(replica.backward(sample) for sample in batch)
    terms = tuple(term for batch in terms for term in batch)

    # 第三个纪元到达后规划换代：训练进行中切换布局，旧副本仍绑定第 0 版行表。
    submit_epoch(2)
    revision = roster.stage(collector.read(2))
    for key in revision.fetch:
        roster.acknowledge(revision, key)
    second_layout = roster.activate(revision)
    assert replicas[0].version == 0 and replicas[0].residency is first_layout
    switched = Replica(table, second_layout, entries)
    assert switched.version == 0  # 新版本尚未发布，旧值仍可服务当前查表
    switched.forward(EmbeddingBag(('z', 'r'), (1.0, 1.0)))

    # 统一聚合各工作端的基础梯度项并整批更新共享行表。
    updates = aggregate_terms(terms, table.width)
    assert updates.keys() == ref_updates.keys()
    for key in updates:
        assert updates[key] == ref_updates[key]
    version = table.apply_batch(updates, step)
    assert version == ref_version == 1
    # 整批更新后两张表逐位相同。
    for key in entries:
        assert table.get(key) == reference.get(key)

    # 下一轮从缓存命中同一行时，读到的是刚更新的值。
    next_replica = Replica(table, second_layout, entries)
    for key in second_layout.rows:
        assert next_replica.lookup(key) == table.get(key, 1)
        assert next_replica.report().hit_count >= 1

    # 便捷入口：在下一轮数据上再次核对分布式与集中式逐位一致。
    round_two = tuple(to_samples(stream, UPSTREAM_NEXT) for stream in streams[1])
    reference_two = SharedTable((key, table.get(key)) for key in entries)
    distributed_version, reports = distributed_round(
        table, round_two, tuple(roster.view() for _ in workers), entries, step=step)
    centralized_round(reference_two, tuple(sample for batch in round_two for sample in batch),
                      step=step)
    for key in entries:
        assert table.get(key) == reference_two.get(key)
    assert distributed_version == table.version == 2

    # 访问回放口径仍可对同一轮请求给出命中与取数代价。
    heldout = tuple((key, weight) for stream in streams[1] for bag in stream for key, weight in bag)
    replay_view = evaluate(entries, roster.view(), heldout)

    print(json.dumps({
        'first_layout': sorted(first_layout.rows),
        'second_layout': sorted(second_layout.rows),
        'weighted_average_dims': len(averaged[0][0]),
        'round_one_reports': [asdict(replica.report()) for replica in replicas],
        'round_two_reports': [asdict(report) for report in reports],
        'updated_version': version,
        'next_round_cache_hits_new_values': True,
        'matches_centralized_training': True,
        'replay': asdict(replay_view),
    }, sort_keys=True))


if __name__ == '__main__':
    main()
