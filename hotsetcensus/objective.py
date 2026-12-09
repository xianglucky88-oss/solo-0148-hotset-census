from dataclasses import dataclass

from .geometry import finite, log_expected, softplus, sigmoid
from .sampling import Draw, Sample


def merge(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


@dataclass(frozen=True, slots=True)
class Pair:
    """One positive against one sampled negative, both scored by inner product.

    The corrected negative subtracts the log expected draw count before the
    binary cross entropy is formed.
    """

    positive: float
    negative: float
    draw: Draw

    def __post_init__(self):
        if not isinstance(self.draw, Draw):
            raise ValueError('pair requires a Draw')
        finite('positive score', self.positive)
        finite('negative score', self.negative)

    @property
    def corrected(self):
        """The negative score with its expected draw count removed in log space."""
        return self.negative - log_expected(self.draw.expected)

    @property
    def margin(self):
        return self.positive - self.corrected

    def cross_entropy(self):
        return softplus(-self.margin)

    @property
    def tail(self):
        """1 - sigmoid(margin): the shared coefficient of all three partials."""
        return 1.0 - sigmoid(self.margin)

    def partials(self):
        """Gradient w.r.t. positive, negative and correction, in that order.

        The correction's partial is the negative's with the opposite sign, so
        subtracting ``log E`` from the negative flips the row-side sign of the
        draw-count term.
        """
        tail = self.tail
        return (-tail, tail, -tail)


@dataclass(frozen=True, slots=True)
class Trace:
    """The scalar scores one shard computed for one sample.

    ``positive`` is the target dot; ``negatives`` holds one dot per draw, in
    draw order.  Nothing but scalars crosses the shard boundary.
    """

    sample: Sample
    draws: tuple[Draw, ...]
    positive: float
    negatives: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.sample, Sample):
            raise ValueError('trace requires a Sample')
        if (not isinstance(self.draws, tuple) or not self.draws or
                any(not isinstance(draw, Draw) for draw in self.draws)):
            raise ValueError('trace requires Draw records')
        if not isinstance(self.negatives, tuple) or len(self.negatives) != len(self.draws):
            raise ValueError('trace requires one negative score per draw')
        finite('positive score', self.positive)
        for score in self.negatives:
            finite('negative score', score)

    def pairs(self):
        return tuple(Pair(self.positive, negative, draw)
                     for draw, negative in zip(self.draws, self.negatives, strict=True))

    @property
    def loss(self):
        return sum(pair.cross_entropy() for pair in self.pairs())

    def mean_cross_entropy(self):
        return self.loss / len(self.draws)


def coefficients(trace):
    """Summed target coefficient and one negative coefficient per draw.

    The target coefficient sums the positive partials; each draw gets its own
    negative partial.  Duplicate draws therefore accumulate naturally.
    """
    if not isinstance(trace, Trace):
        raise ValueError('coefficients require a Trace')
    target = 0.0
    negative = []
    for pair in trace.pairs():
        positives, negatives, _ = pair.partials()
        target += positives
        negative.append(negatives)
    return target, tuple(negative)


@dataclass(frozen=True, slots=True)
class Learned:
    """One sample's loss, its own gradient and each touched row's gradient.

    ``gradients`` is sorted by row key; each entry names the row, the owner
    holding its vector, and the settled gradient.  ``gradient`` is the sample's
    gradient, summed over the exposures each owner returned.
    """

    sample: str
    draws: int
    loss: float
    gradient: tuple[float, ...]
    gradients: tuple[tuple[str, str, tuple[float, ...]], ...]

    def __post_init__(self):
        if not isinstance(self.sample, str) or not self.sample:
            raise ValueError('learned sample name must be a nonempty string')
        if type(self.draws) is not int or self.draws < 1:
            raise ValueError('learned draw count must be a positive integer')
        if type(self.loss) is not float or self.loss < 0.0:
            raise ValueError('learned loss must be a nonnegative float')
        if not isinstance(self.gradient, tuple) or not self.gradient:
            raise ValueError('learned sample gradient must be a nonempty vector')
        keys = []
        for key, owner, gradient in self.gradients:
            for value, label in ((key, 'row key'), (owner, 'row owner')):
                if not isinstance(value, str) or not value:
                    raise ValueError(f'learned gradient {label} must be a nonempty string')
            if not isinstance(gradient, tuple) or not gradient:
                raise ValueError('learned gradients must be nonempty vectors')
            keys.append(key)
        if keys != sorted(set(keys)):
            raise ValueError('learned gradients must be sorted and unique')
        if len(self.gradients) < 2:
            raise ValueError('a sample needs one target and at least one negative')

    def mean_cross_entropy(self):
        return self.loss / self.draws

    def rows(self):
        """Per-row gradients, keyed by row and stripped of owner labels."""
        return {key: gradient for key, _, gradient in self.gradients}


def learn(trace, owners, sample_gradient):
    """Route one sample's gradients to every row owner it touched.

    ``owners`` maps each involved row key to the owner holding its vector.  The
    target row gets the summed positive partial, each drawn row its negative
    partial, each contribution being that coefficient scaled by the sample
    vector.  Coefficients come from the trace's inner products, so a shard that
    computed them for another owner's rows still routes identical numbers.
    """
    if not isinstance(trace, Trace):
        raise ValueError('learning requires a Trace')
    target = trace.sample.target
    positive, negative = coefficients(trace)
    vector = trace.sample.vector
    entries = [(target, tuple(positive * value for value in vector))]
    for draw, coefficient in zip(trace.draws, negative, strict=True):
        entries.append((draw.key, tuple(coefficient * value for value in vector)))
    settled = {}
    for key, gradient in entries:
        if key not in owners:
            raise ValueError(f'no owner holds row {key!r}')
        prior = settled.get(key)
        settled[key] = gradient if prior is None else merge(prior, gradient)
    gradients = tuple(sorted((key, owners[key], gradient) for key, gradient in settled.items()))
    return Learned(trace.sample.name, len(trace.draws), float(trace.loss), sample_gradient, gradients)
