from dataclasses import dataclass

from .samples import GradientTerm, sample_terms, weighted_average
from .table import SharedTable


@dataclass(frozen=True, slots=True)
class CacheReport:
    """本轮查表的命中与取数代价，与 ``replay.evaluate`` 的口径一致。"""

    request_count: int
    hit_count: int
    miss_count: int
    fetched_bytes: int


class Replica:
    """工作端在某个表版本上的嵌入缓存副本。

    副本绑定建本时生效的表版本和 residency 布局：整轮训练都从同一不可变
    版本取值，期间 roster 切换布局不影响本轮查表。命中直接读本地缓存，未驻留
    的行按 miss 记账并惰性从该版本回填，下一轮重新建本后即从新版本取值。
    """

    def __init__(self, table, residency, entries=None, *, version=None):
        if not isinstance(table, SharedTable):
            raise ValueError('replica requires a shared table')
        number, snapshot = table.snapshot(version)
        for key in residency.rows:
            if key not in snapshot:
                raise KeyError(f'resident row {key!r} is outside the shared table')
        self._table = table
        self._version = number
        self._residency = residency
        self._entries = entries
        self._cache = {key: snapshot[key] for key in residency.rows}
        self._hits = 0
        self._misses = 0
        self._fetched = 0

    @property
    def version(self):
        return self._version

    @property
    def residency(self):
        return self._residency

    def lookup(self, key):
        cached = self._cache.get(key)
        if cached is not None:
            self._hits += 1
            return cached
        value = self._table.get(key, self._version)
        self._cache[key] = value
        self._misses += 1
        if self._entries is not None:
            self._fetched += self._entries[key].size
        return value

    def forward(self, bag):
        """返回该嵌入袋在本端样本上的加权平均向量。"""
        return weighted_average(bag, self.lookup)

    def backward(self, sample):
        """用上游梯度拆出本样本对各成员行的基础梯度项。"""
        terms = sample_terms(sample.bag, sample.upstream, self._table.width)
        for term in terms:
            if term.key not in self._cache:
                raise KeyError(f'row {term.key!r} was not looked up before backward')
        return terms

    def train(self, samples):
        """跑完本端一批样本：逐袋查表前向、上游梯度反传，返回基础梯度项。"""
        terms = []
        for sample in samples:
            self.forward(sample.bag)
            terms.extend(self.backward(sample))
        return tuple(terms)

    def report(self):
        return CacheReport(self._hits + self._misses, self._hits, self._misses, self._fetched)
