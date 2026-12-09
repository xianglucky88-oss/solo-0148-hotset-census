import math

from .replica import Replica
from .samples import GradientTerm, Sample, sample_terms, weighted_average
from .table import SharedTable


def aggregate_terms(terms, width):
    """把逐样本基础梯度项按行、按维聚合成整批梯度。

    每个维度都用 ``math.fsum`` 求和，与项到达的分组与顺序无关，因此各工作端
    分别回传与集中式一次性求和在数值上完全一致。
    """
    grouped = {}
    for term in terms:
        if not isinstance(term, GradientTerm):
            raise ValueError('training only accepts GradientTerm contributions')
        if type(term.dim) is not int or not 0 <= term.dim < width:
            raise ValueError('gradient term targets an invalid dimension')
        grouped.setdefault(term.key, {}).setdefault(term.dim, []).append(term.value)
    return {key: tuple(math.fsum(values.get(axis, ())) for axis in range(width))
            for key, values in grouped.items()}


def distributed_round(table, worker_samples, residencies, entries=None, *, step):
    """多工作端整批训练：本地加权平均查表、回传统一聚合、共享表整批更新。

    ``worker_samples`` 与 ``residencies`` 按工作端一一对应。每个副本在自己建本时
    生效的表版本与布局上跑完本轮；所有基础梯度项在提交前统一聚合，更新只发布
    一次。返回 ``(新版本号, 各副本报告)``。
    """
    if not isinstance(table, SharedTable):
        raise ValueError('training requires a shared table')
    if len(worker_samples) != len(residencies) or not worker_samples:
        raise ValueError('each worker needs one sample batch and one residency')
    replicas, terms = [], []
    for samples, residency in zip(worker_samples, residencies, strict=True):
        replica = Replica(table, residency, entries)
        if any(not isinstance(sample, Sample) for sample in samples):
            raise ValueError('worker batches must contain Sample records')
        replicas.append(replica)
        terms.extend(replica.train(samples))
    updates = aggregate_terms(terms, table.width)
    version = table.apply_batch(updates, step)
    return version, tuple(replica.report() for replica in replicas)


def centralized_round(table, samples, *, step, version=None):
    """同一版行表上的集中训练参照实现，供逐位核对分布式结果。"""
    number, snapshot = table.snapshot(version)
    terms = []
    for sample in samples:
        if not isinstance(sample, Sample):
            raise ValueError('reference training only accepts Sample records')
        weighted_average(sample.bag, lambda key: snapshot[key])
        terms.extend(sample_terms(sample.bag, sample.upstream, table.width))
    updates = aggregate_terms(terms, table.width)
    return table.apply_batch(updates, step), updates
