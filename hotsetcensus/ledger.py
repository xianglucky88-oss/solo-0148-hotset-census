from threading import RLock

from .inbox import Receipt, store
from .publish import drain
from .verification import check
from .window import window


class Collector:
    def __init__(self, policy):
        self.policy = policy
        self._current = -1
        self._pending = {}
        self._retained = {}
        self._lock = RLock()

    @property
    def watermark(self):
        with self._lock:
            return self._current

    def submit(self, packet):
        if packet.worker not in self.policy.workers:
            raise ValueError('worker is outside the census')
        check(packet, self.policy.shape)
        with self._lock:
            if packet.epoch <= self._current:
                epoch = self._retained.get(packet.epoch)
                if epoch is None or packet not in epoch.sources:
                    raise ValueError('retired or conflicting packet identity')
                return Receipt(False, (), self._current)
            if packet.epoch > self._current + self.policy.pending_epochs:
                raise ValueError('packet lies beyond the open epoch span')
            added = store(self._pending, packet)
            emitted = drain(self._pending, self._retained, self._current, self.policy)
            if emitted:
                self._current = emitted[-1]
            return Receipt(added, emitted, self._current)

    def read(self, span):
        with self._lock:
            return window(self.policy, self._retained, self._current, span)
