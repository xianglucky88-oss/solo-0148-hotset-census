from collections import Counter


def usage(entries, selected):
    result = Counter()
    for key in selected:
        row = entries[key]
        result[row.owner] += row.size
    return tuple(sorted(result.items()))


def compute_bytes(entries, keys):
    return sum(entries[key].size for key in keys)
