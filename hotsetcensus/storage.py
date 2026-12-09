from collections.abc import Mapping

from .geometry import dot, finite, name, vector


def merge(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def settle(pieces):
    """Sum gradient pieces per row in (row, sample) order, independent of arrival."""
    settled = {}
    for (key, _), piece in sorted(pieces.items(), key=lambda item: item[0]):
        prior = settled.get(key)
        settled[key] = piece if prior is None else merge(prior, piece)
    return tuple(sorted(settled.items()))


class Holder:
    """Row vectors and the gradients accumulated against them at one owner.

    Vectors never cross an owner boundary: ``dots`` returns scalar scores and
    ``apply`` keeps the row gradient locally.  ``apply`` hands back each row's
    exposure, ``coefficient`` times the row vector, never the row itself.
    Pieces keyed by ``(row, sample)`` settle in sorted order, so the stored
    gradient is independent of shard order and arrival order.
    """

    def __init__(self, rows, label='rows'):
        if not isinstance(rows, Mapping):
            raise ValueError(f'{label} must map row keys to vectors')
        self._vectors = {}
        for key, value in rows.items():
            name(key, 'row key')
            self._vectors[key] = vector(value, f'row {key!r} vector')
        self._pieces = {}

    def keys(self):
        return tuple(sorted(self._vectors))

    def holds(self, key):
        return key in self._vectors

    def dots(self, sample_vector, keys):
        vector(sample_vector, 'sample vector')
        keys = tuple(keys)
        for key in keys:
            if key not in self._vectors:
                raise ValueError(f'holder does not hold row {key!r}')
        return {key: dot(sample_vector, self._vectors[key]) for key in keys}

    def apply(self, sample_vector, entries):
        """Store ``coefficient * sample`` per row; return each row's exposure.

        ``entries`` is an ordered ``(sample, key, coefficient)`` sequence.  The
        returned tuple aligns with it: element *i* is ``coefficient`` times the
        row vector, the row's contribution to the sample gradient.  Every entry
        is stored, so duplicate draws of one row accumulate.  Calls accumulate
        across samples too; a holder is meant to be used once per training run
        and re-created (or its gradients read) before another run.
        """
        sample_vector = vector(sample_vector, 'sample vector')
        exposure = []
        for sample, key, coefficient in entries:
            name(sample, 'sample name')
            if key not in self._vectors:
                raise ValueError(f'holder does not hold row {key!r}')
            weight = finite('gradient coefficient', coefficient)
            exposure.append(tuple(weight * value for value in self._vectors[key]))
            slot = (key, sample)
            piece = tuple(weight * value for value in sample_vector)
            prior = self._pieces.get(slot)
            self._pieces[slot] = piece if prior is None else merge(prior, piece)
        return tuple(exposure)

    def gradients(self):
        return settle(self._pieces)


class Owner(Holder):
    """A holder that names the node responsible for its rows."""

    def __init__(self, owner_name, rows):
        self.name = name(owner_name, 'owner name')
        super().__init__(rows, 'owner rows')


class Cluster:
    """A partitioned row table; every row lives on exactly one owner.

    ``dots`` and ``apply`` route each key to its owner's holder, so scores are
    formed and gradients stored beside the vectors.  The caller sees only
    scalars and the settled per-row gradients.
    """

    def __init__(self, parts):
        if not isinstance(parts, Mapping) or not parts:
            raise ValueError('parts must name at least one owner')
        self._owners = {}
        homes = {}
        for owner_name, rows in dict(parts).items():
            owner = Owner(owner_name, rows)
            self._owners[owner_name] = owner
            for key in owner.keys():
                if key in homes:
                    raise ValueError(f'row {key!r} is owned twice')
                homes[key] = owner_name
        self._home = homes

    @property
    def owners(self):
        return tuple(sorted(self._owners))

    def keys(self):
        return tuple(sorted(self._home))

    def owner_of(self, key):
        if key not in self._home:
            raise ValueError(f'cluster does not hold row {key!r}')
        return self._home[key]

    def dots(self, sample_vector, keys):
        keys = tuple(keys)
        routed = {owner: [] for owner in self.owners}
        for key in keys:
            routed[self.owner_of(key)].append(key)
        scores = {}
        for owner in self.owners:
            if routed[owner]:
                scores.update(self._owners[owner].dots(sample_vector, routed[owner]))
        return scores

    def apply(self, sample_vector, entries):
        routed = {owner: [] for owner in self.owners}
        for index, (sample, key, coefficient) in enumerate(entries):
            name(sample, 'sample name')
            routed[self.owner_of(key)].append((index, sample, key, coefficient))
        exposure = [None] * len(entries)
        for owner in self.owners:
            batch = routed[owner]
            if not batch:
                continue
            local = self._owners[owner].apply(
                sample_vector,
                tuple((sample, key, coefficient) for _, sample, key, coefficient in batch))
            for (index, _, _, _), part in zip(batch, local, strict=True):
                exposure[index] = part
        return tuple(exposure)

    def gradients(self):
        merged = {}
        for owner in self.owners:
            for key, gradient in self._owners[owner].gradients():
                if key in merged:
                    raise ValueError(f'row {key!r} was settled twice')
                merged[key] = gradient
        return tuple(sorted(merged.items()))

    def containers(self):
        """Per-owner view: owner name to its settled ``(row, gradient)`` pairs."""
        return tuple((owner, self._owners[owner].gradients()) for owner in self.owners)


class Table(Cluster):
    """One process holding every row, the centralised reference layout.

    Every vector sits in one :class:`Holder`, yet each row still remembers which
    owner *would* have held it, so sharded and centralised runs produce exactly
    comparable losses, mean cross entropies and labelled gradients.
    """

    def __init__(self, parts):
        if not isinstance(parts, Mapping) or not parts:
            raise ValueError('parts must name at least one owner')
        merged = {}
        homes = {}
        for owner_name, rows in dict(parts).items():
            name(owner_name, 'owner name')
            if not isinstance(rows, Mapping):
                raise ValueError('owner rows must map row keys to vectors')
            for key, value in rows.items():
                name(key, 'row key')
                if key in merged:
                    raise ValueError(f'row {key!r} is owned twice')
                merged[key] = vector(value, f'row {key!r} vector')
                homes[key] = owner_name
        self._table = Holder(merged, 'table rows')
        self._home = homes

    @property
    def owners(self):
        return tuple(sorted(set(self._home.values())))

    def keys(self):
        return tuple(sorted(self._home))

    def owner_of(self, key):
        if key not in self._home:
            raise ValueError(f'table does not hold row {key!r}')
        return self._home[key]

    def dots(self, sample_vector, keys):
        return self._table.dots(sample_vector, keys)

    def apply(self, sample_vector, entries):
        return self._table.apply(sample_vector, entries)

    def gradients(self):
        return self._table.gradients()

    def containers(self):
        grouped = {}
        for key, gradient in self._table.gradients():
            grouped.setdefault(self._home[key], []).append((key, gradient))
        return tuple((owner, tuple(sorted(grouped[owner]))) for owner in self.owners)
