class Candidates:
    def __init__(self, limit):
        self.limit = limit
        self.counts = {}
        self.loss = 0

    def add(self, key, weight):
        if key in self.counts:
            self.counts[key] += weight
            return
        if len(self.counts) == self.limit:
            cut = min(weight, min(self.counts.values()))
            self.loss += cut
            self.counts = {key: count - cut for key, count in self.counts.items() if count > cut}
            weight -= cut
        if weight:
            self.counts[key] = weight

    def snapshot(self):
        return tuple(sorted(self.counts.items()))
