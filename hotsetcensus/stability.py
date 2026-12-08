from dataclasses import dataclass

from .accounting import compute_bytes


@dataclass(frozen=True, slots=True)
class Turnover:
    survived: tuple[str, ...]
    staged_bytes: int
    dropped_bytes: int


def turnover(entries, before, after):
    return Turnover(tuple(sorted(before.rows & after.rows)),
                    compute_bytes(entries, after.rows - before.rows),
                    compute_bytes(entries, before.rows - after.rows))
