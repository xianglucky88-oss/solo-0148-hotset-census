from dataclasses import dataclass

from .merge import Tally


@dataclass(frozen=True, slots=True)
class Epoch:
    number: int
    tally: Tally
    sources: tuple
