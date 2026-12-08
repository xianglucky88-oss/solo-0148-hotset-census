from threading import Lock
from types import MappingProxyType

from .planning import plan
from .residency import Residency
from .transfer import Transfer


class StaleTransfer(ValueError):
    pass


class Roster:
    def __init__(self, entries, limits):
        self.entries = MappingProxyType(dict(entries))
        self.limits = limits
        self._active = Residency()
        self._transfer = None
        self._lock = Lock()

    def view(self):
        with self._lock:
            return self._active

    def stage(self, heat, *, pinned=frozenset()):
        previous = self.view()
        proposal = plan(heat, self.entries, self.limits, previous, pinned=pinned)
        with self._lock:
            if self._active is not previous or self._transfer is not None:
                raise StaleTransfer('placement changed or another transfer is active')
            self._transfer = Transfer(proposal)
        return proposal

    def _get(self, proposal):
        if self._transfer is None or self._transfer.proposal is not proposal:
            raise StaleTransfer('proposal is not the active transfer')
        return self._transfer

    def acknowledge(self, proposal, key):
        with self._lock:
            self._transfer = self._get(proposal).acknowledge(key)
            return self._transfer.ready

    def abort(self, proposal):
        with self._lock:
            self._get(proposal)
            self._transfer = None

    def activate(self, proposal):
        with self._lock:
            transfer = self._get(proposal)
            if not transfer.ready:
                raise ValueError('all new rows must be staged before activation')
            self._active = Residency(self._active.generation + 1, frozenset(proposal.selected), proposal.interval[1])
            self._transfer = None
            return self._active
