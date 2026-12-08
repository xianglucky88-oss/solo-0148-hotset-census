from .candidates import Candidates
from .counters import Matrix
from .packet import Packet


class Counter:
    def __init__(self, worker, epoch, shape):
        if not isinstance(worker, str) or not worker or type(epoch) is not int or epoch < 0:
            raise ValueError('invalid packet identity')
        self.worker, self.epoch, self.shape = worker, epoch, shape
        self._matrix = Matrix(shape)
        self._heavy = Candidates(shape.candidates)
        self._sealed = None

    def add(self, key, multiplicity=1):
        if self._sealed is not None:
            raise RuntimeError('sealed counters cannot ingest requests')
        if not isinstance(key, str) or not key or type(multiplicity) is not int or multiplicity <= 0:
            raise ValueError('request requires row key and positive multiplicity')
        self._matrix.increment(key, multiplicity)
        self._heavy.add(key, multiplicity)

    def seal(self):
        if self._sealed is None:
            self._sealed = Packet(self.worker, self.epoch, self.shape, self._matrix.total,
                                  self._matrix.snapshot(), self._heavy.snapshot(), self._heavy.loss)
        return self._sealed
