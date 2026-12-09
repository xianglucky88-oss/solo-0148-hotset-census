from dataclasses import dataclass
import math


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def vector(value, *, name='vector'):
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f'{name} must be a non-empty sequence of numbers')
    if any(not finite_number(component) for component in value):
        raise ValueError(f'{name} contains a non-finite component')
    return tuple(float(component) for component in value)


def positive_weight(value):
    if not finite_number(value) or value <= 0:
        raise ValueError('bag weights must be positive finite numbers')
    return float(value)


@dataclass(frozen=True, slots=True)
class EmbeddingBag:
    """一次嵌入袋查表：成员行 ``rows`` 按 ``weights`` 做加权平均。"""

    rows: tuple[str, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        rows, weights = self.rows, self.weights
        if (not isinstance(rows, tuple) or not rows or
                any(not isinstance(key, str) or not key for key in rows)):
            raise ValueError('embedding bag needs non-empty nonempty row keys')
        if not isinstance(weights, tuple) or len(weights) != len(rows):
            raise ValueError('embedding bag weights must match its rows')
        object.__setattr__(self, 'rows', rows)
        object.__setattr__(self, 'weights', tuple(positive_weight(weight) for weight in weights))

    @property
    def weight_total(self):
        return math.fsum(self.weights)


@dataclass(frozen=True, slots=True)
class Sample:
    """本端训练样本：嵌入袋描述与上游回传的同维梯度。"""

    bag: EmbeddingBag
    upstream: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'upstream', vector(self.upstream, name='upstream gradient'))


@dataclass(frozen=True, slots=True)
class GradientTerm:
    """单条样本对某一行某个维度贡献的基础梯度项。"""

    key: str
    dim: int
    value: float


def weighted_average(bag, lookup):
    """按袋权重对成员行向量做加权平均，累加使用 ``math.fsum``。"""
    members = [lookup(key) for key in bag.rows]
    width = len(members[0])
    if any(len(row) != width for row in members):
        raise ValueError('embedding rows in a bag must share one dimension')
    denom = bag.weight_total
    return tuple(math.fsum(weight * row[axis] for weight, row in zip(bag.weights, members, strict=True))
                 / denom for axis in range(width))


def sample_terms(bag, upstream, width):
    """把上游梯度按归一化袋权重拆成逐行的基础梯度项。"""
    if len(upstream) != width:
        raise ValueError('upstream gradient dimension does not match the table')
    denom = bag.weight_total
    terms = []
    for key, weight in zip(bag.rows, bag.weights, strict=True):
        share = weight / denom
        for axis, grad in enumerate(upstream):
            terms.append(GradientTerm(key, axis, share * grad))
    return tuple(terms)
