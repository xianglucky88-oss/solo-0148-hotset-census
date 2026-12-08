from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Limits:
    capacity: MappingProxyType
    transfer: int
    fetch_cost: int = 0

    def __post_init__(self):
        capacity, transfer, fetch_cost = self.capacity, self.transfer, self.fetch_cost
        if any(not isinstance(key, str) or not key or type(val) is not int or val < 0
               for key, val in capacity.items()):
            raise ValueError('invalid owner capacity')
        if any(type(val) is not int or val < 0 for val in (transfer, fetch_cost)):
            raise ValueError('transfer and fetch costs must be nonnegative integers')
        object.__setattr__(self, 'capacity', MappingProxyType(dict(capacity)))
