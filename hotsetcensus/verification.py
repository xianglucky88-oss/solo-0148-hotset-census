from .counters import point_upper


def valid_number(value):
    return type(value) is int and value >= 0


def check(packet, shape):
    if packet.shape != shape or not valid_number(packet.epoch):
        raise ValueError('wrong packet shape or epoch')
    if not valid_number(packet.total) or not valid_number(packet.loss):
        raise ValueError('invalid packet mass')
    if (not isinstance(packet.matrix, tuple) or len(packet.matrix) != shape.depth or
            any(not isinstance(r, tuple) or len(r) != shape.width or
                not all(map(valid_number, r)) or sum(r) != packet.total for r in packet.matrix)):
        raise ValueError('invalid counter matrix')
    if not isinstance(packet.candidates, tuple) or len(packet.candidates) > shape.candidates:
        raise ValueError('invalid candidate table')
    keys = []
    mass = 0
    for entry in packet.candidates:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError('invalid candidate row')
        key, count = entry
        if (not isinstance(key, str) or not key or not valid_number(count) or count == 0 or
                count > point_upper(packet.matrix, key, shape)):
            raise ValueError('candidate exceeds sketch evidence')
        keys.append(key)
        mass += count
    if keys != sorted(set(keys)) or mass + packet.loss * (shape.candidates + 1) != packet.total:
        raise ValueError('candidate set or remaining mass is invalid')
