from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Choice:
    score: int = 0
    keys: tuple[str, ...] = ()

    def prefer(self, other):
        return (-self.score, len(self.keys), self.keys) < (-other.score, len(other.keys), other.keys)

    def combine(self, other):
        return Choice(self.score + other.score, tuple(sorted(self.keys + other.keys)))


def keep(frontier, state, option):
    if state not in frontier or option.prefer(frontier[state]):
        frontier[state] = option
