from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Proposal:
    expected_generation: int
    interval: tuple[int, int]
    selected: tuple[str, ...]
    fetch: tuple[str, ...]
    evict: tuple[str, ...]
    benefit: int
    transferred_bytes: int
    owner_bytes: tuple[tuple[str, int], ...]
