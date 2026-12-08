from .selection import Choice, keep


def owner_choices(offers, capacity, transfer):
    states = {(0, 0): Choice()}
    for offer in offers:
        options = {} if offer.required else states.copy()
        for (used, fetched), current in states.items():
            nxt = used + offer.bytes, fetched + offer.transfer
            if nxt[0] <= capacity and nxt[1] <= transfer:
                pick = current.combine(Choice(offer.benefit, (offer.key,)))
                keep(options, nxt, pick)
        states = options
        if not states:
            return {}
    cheapest = {}
    for (_, fetched), choice in states.items():
        keep(cheapest, fetched, choice)
    return cheapest
