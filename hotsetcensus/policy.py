from dataclasses import dataclass

from .shape import Shape


@dataclass(frozen=True, slots=True)
class Policy:
    workers: tuple[str, ...]
    shape: Shape
    horizon: int = 3
    pending_epochs: int = 4

    def __post_init__(self):
        if (not isinstance(self.workers, tuple) or not self.workers or
                any(not isinstance(w, str) or not w for w in self.workers) or
                tuple(sorted(set(self.workers))) != self.workers):
            raise ValueError('workers must be a sorted tuple of unique names')
        if any(type(value) is not int or value < 1 for value in (self.horizon, self.pending_epochs)):
            raise ValueError('retention and pending spans must be positive')
