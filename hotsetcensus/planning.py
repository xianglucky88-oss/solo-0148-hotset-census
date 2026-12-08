from .accounting import usage
from .global_dp import allocate
from .offers import gather
from .owner_dp import owner_choices
from .proposal import Proposal


def plan(heat, entries, limits, resident, *, pinned=frozenset()):
    pinset = frozenset(pinned)
    if not entries.keys() >= (pinset | resident.rows):
        raise ValueError('pinned or resident row is outside the catalog')
    if heat.last <= resident.planned_through:
        raise ValueError('window already applied or superseded')
    offers = gather(heat, entries, limits, resident.rows, pinset)
    groups = (owner_choices(offers[owner], limits.capacity[owner], limits.transfer)
              for owner in sorted(offers))
    best, spend = allocate(groups, limits.transfer)
    selected = set(best.keys)
    return Proposal(resident.generation, (heat.first, heat.last), best.keys,
                    tuple(sorted(selected - resident.rows)), tuple(sorted(resident.rows - selected)),
                    best.score, spend, usage(entries, best.keys))
