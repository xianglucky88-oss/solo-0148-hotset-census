from dataclasses import dataclass

from .shape import Shape


@dataclass(frozen=True, slots=True)
class Packet:
    worker: str
    epoch: int
    shape: Shape
    total: int
    matrix: tuple[tuple[int, ...], ...]
    candidates: tuple[tuple[str, int], ...]
    loss: int
