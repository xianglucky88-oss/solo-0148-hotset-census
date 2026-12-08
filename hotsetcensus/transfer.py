from dataclasses import dataclass

from .proposal import Proposal


@dataclass(frozen=True, slots=True)
class Transfer:
    proposal: Proposal
    staged: frozenset[str] = frozenset()

    @property
    def ready(self):
        return self.staged == frozenset(self.proposal.fetch)

    def acknowledge(self, key):
        if key not in self.proposal.fetch:
            raise ValueError('row is outside the required fetch set')
        return Transfer(self.proposal, self.staged | {key})
