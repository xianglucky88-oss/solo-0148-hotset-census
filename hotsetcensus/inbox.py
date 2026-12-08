from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Receipt:
    added: bool
    published: tuple[int, ...]
    watermark: int


def store(pending, packet):
    bucket = pending.setdefault(packet.epoch, {})
    prior = bucket.get(packet.worker)
    if prior is not None and prior != packet:
        raise ValueError('conflicting packet for an existing worker epoch')
    if prior is not None:
        return False
    bucket[packet.worker] = packet
    return True
