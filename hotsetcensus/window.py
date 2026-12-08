from dataclasses import dataclass

from .merge import Tally, combine


@dataclass(frozen=True, slots=True)
class Heat:
    first: int
    last: int
    totals: Tally


def window(policy, retained, watermark, span):
    if type(span) is not int or not 1 <= span <= policy.horizon:
        raise ValueError('window length is outside retention')
    begin = watermark - span + 1
    if begin not in retained:
        raise ValueError('a complete window is not available')
    return Heat(begin, watermark, combine(policy.shape, (retained[i].tally for i in range(begin, watermark + 1))))
