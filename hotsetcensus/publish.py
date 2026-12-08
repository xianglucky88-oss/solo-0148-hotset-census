from .epoch import Epoch
from .merge import combine


def drain(pending, retained, current, policy):
    published = []
    while current + 1 in pending and len(pending[current + 1]) == len(policy.workers):
        current += 1
        bucket = pending.pop(current)
        ordered = tuple(bucket[worker] for worker in policy.workers)
        retained[current] = Epoch(current, combine(policy.shape, ordered), ordered)
        if len(retained) > policy.horizon:
            del retained[current - policy.horizon]
        published.append(current)
    return tuple(published)
