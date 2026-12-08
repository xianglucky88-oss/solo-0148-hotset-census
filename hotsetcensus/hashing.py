from hashlib import blake2b


def columns(key, shape):
    encoded = key.encode('utf-8')
    return tuple(int.from_bytes(blake2b(encoded, digest_size=8,
                                      person=b'hotset' + bytes([i])).digest(), 'big') % shape.width
                 for i in range(shape.depth))
