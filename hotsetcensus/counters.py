from .hashing import columns


class Matrix:
    def __init__(self, shape):
        self.shape = shape
        self.rows = [[0] * shape.width for _ in range(shape.depth)]
        self.total = 0

    def increment(self, key, weight):
        for row, column in zip(self.rows, columns(key, self.shape), strict=True):
            row[column] += weight
        self.total += weight

    def snapshot(self):
        return tuple(tuple(row) for row in self.rows)


def point_upper(rows, key, shape):
    return min(row[column] for row, column in zip(rows, columns(key, shape), strict=True))
