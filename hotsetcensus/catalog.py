from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Row:
    key: str
    owner: str
    size: int
    miss_cost: int

    def __post_init__(self):
        if any(not isinstance(token, str) or not token for token in (self.key, self.owner)):
            raise ValueError('row and owner names must be nonempty strings')
        if type(self.size) is not int or self.size < 1 or type(self.miss_cost) is not int or self.miss_cost < 0:
            raise ValueError('row size must be positive and miss cost nonnegative')


def catalog(rows):
    entries = {}
    for row in rows:
        if row.key in entries:
            raise ValueError(f'duplicate row {row.key!r}')
        entries[row.key] = row
    return MappingProxyType(entries)
