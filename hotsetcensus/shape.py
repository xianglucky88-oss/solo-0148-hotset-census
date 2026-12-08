from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Shape:
    width: int = 64
    depth: int = 4
    candidates: int = 24

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.width, self.depth, self.candidates)):
            raise ValueError('census dimensions must be positive integers')
        if self.depth > 64:
            raise ValueError('at most 64 hash rows')
