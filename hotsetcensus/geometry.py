from math import exp, isfinite, log


def numerics(vector):
    return (isinstance(vector, tuple) and bool(vector) and
            all(type(value) in (int, float) and isfinite(value) for value in vector))


def finite(name, value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def name(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label} must be a nonempty string')
    return value


def vector(value, label):
    if not numerics(value):
        raise ValueError(f'{label} must be a nonempty finite vector')
    return tuple(float(item) for item in value)


def dot(left, right):
    """Plain inner product; both operands must share a dimension."""
    if len(left) != len(right):
        raise ValueError('dot operands require equal dimensions')
    total = 0.0
    for a, b in zip(left, right, strict=True):
        total += a * b
    return total


def softplus(value):
    """log(1 + exp(value)) without overflow."""
    return max(value, 0.0) + log(exp(-abs(value)) + 1.0)


def sigmoid(value):
    """logistic(value) without overflow."""
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-value))
    head = exp(value)
    return head / (1.0 + head)


def log_expected(expected):
    """Log of the expected draw count: the correction applied to a negative."""
    if type(expected) not in (int, float) or not isfinite(expected) or expected <= 0:
        raise ValueError('expected draw count must be a positive finite number')
    return log(float(expected))
