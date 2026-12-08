from dataclasses import dataclass

from .candidates import Candidates
from .counters import Matrix
from .shape import Shape


@dataclass(frozen=True, slots=True)
class Tally:
    shape: Shape
    total: int
    matrix: tuple[tuple[int, ...], ...]
    retained: tuple[tuple[str, int], ...]
    loss: int


def combine(shape, summaries):
    matrix = Matrix(shape)
    candidates = Candidates(shape.candidates)
    prior_loss = 0
    for summary in summaries:
        if summary.shape != shape:
            raise ValueError('cannot merge incompatible sketches')
        for dest, source in zip(matrix.rows, summary.matrix, strict=True):
            for i, value in enumerate(source):
                dest[i] += value
        matrix.total += summary.total
        prior_loss += summary.loss
        rows = summary.retained if isinstance(summary, Tally) else summary.candidates
        for key, weight in rows:
            candidates.add(key, weight)
    return Tally(shape, matrix.total, matrix.snapshot(), candidates.snapshot(), prior_loss + candidates.loss)
