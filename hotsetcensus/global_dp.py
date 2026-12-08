from .selection import Choice, keep


class Infeasible(ValueError):
    pass


def allocate(owner_options, transfer):
    possible = {0: Choice()}
    for options in owner_options:
        projected = {}
        for used, selected in possible.items():
            for cost, choice in options.items():
                if cost + used <= transfer:
                    keep(projected, cost + used, selected.combine(choice))
        if not projected:
            raise Infeasible('pinned rows exceed owner or transfer capacity')
        possible = projected
    spend, best = min(possible.items(), key=lambda view: (
        -view[1].score, view[0], len(view[1].keys), view[1].keys,
    ))
    return best, spend
