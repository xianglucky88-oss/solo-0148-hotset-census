import math
import random
from collections.abc import Mapping
from threading import Lock
from types import MappingProxyType

from .samples import finite_number, vector


class SharedTable:
    """版本化的共享嵌入行表。

    行向量不可变地保存在快照中：任一已发布版本都能继续被旧副本查表，
    而 :meth:`apply_batch` 原子发布下一版本，因此新一轮的命中会读到更新值。
    """

    def __init__(self, rows):
        table = {}
        width = None
        for key, value in rows:
            if not isinstance(key, str) or not key:
                raise ValueError('row keys must be nonempty strings')
            if key in table:
                raise ValueError(f'duplicate row {key!r}')
            table[key] = vector(value)
            if width is None:
                width = len(table[key])
            elif len(table[key]) != width:
                raise ValueError('all embedding rows must share one dimension')
        if not table:
            raise ValueError('shared table needs at least one row')
        self._width = width
        self._versions = [(0, MappingProxyType(table))]
        self._lock = Lock()

    @classmethod
    def random(cls, keys, dim, seed, *, scale=1.0):
        if type(dim) is not int or dim < 1:
            raise ValueError('embedding dimension must be a positive integer')
        if not finite_number(scale) or scale <= 0:
            raise ValueError('initialization scale must be positive')
        rng = random.Random(seed)
        return cls((key, tuple(rng.uniform(-scale, scale) for _ in range(dim))) for key in keys)

    @property
    def width(self):
        return self._width

    @property
    def version(self):
        with self._lock:
            return self._versions[-1][0]

    def snapshot(self, version=None):
        with self._lock:
            number = self._versions[-1][0] if version is None else version
            for published, table in reversed(self._versions):
                if published == number:
                    return number, table
            raise ValueError(f'version {number} was never published')

    def get(self, key, version=None):
        number, table = self.snapshot(version)
        try:
            return table[key]
        except KeyError:
            raise KeyError(f'row {key!r} is outside the shared table') from None

    def apply_batch(self, updates, step):
        """按整批聚合梯度做一次 SGD 更新并原子发布新版本。

        ``updates`` 把行键映射到与行同宽的梯度向量，更新规则为
        ``row <- row - step * gradient``。空批次也会发布一个新的不可变快照。
        """
        if not finite_number(step) or step <= 0:
            raise ValueError('learning step must be positive and finite')
        if not isinstance(updates, Mapping):
            raise ValueError('batch updates must map row keys to gradient vectors')
        with self._lock:
            number, current = self._versions[-1]
            next_table = dict(current)
            for key, gradient in updates.items():
                if key not in current:
                    raise KeyError(f'row {key!r} is outside the shared table')
                gradient = vector(gradient, name=f'gradient for {key!r}')
                if len(gradient) != self._width:
                    raise ValueError(f'gradient for {key!r} has the wrong dimension')
                row = current[key]
                next_table[key] = tuple(row[axis] - step * gradient[axis]
                                        for axis in range(self._width))
            published = number + 1
            self._versions.append((published, MappingProxyType(next_table)))
            return published
