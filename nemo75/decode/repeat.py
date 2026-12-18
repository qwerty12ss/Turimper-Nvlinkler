"""Bounded suffix index for proposals within a single greedy response."""


class Continuations:
    def __init__(self):
        self.cursor = 0
        self.starts = {}

    def find(self, out, cap, first, gap):
        # Do not let a history entry refer to tokens still being verified.
        if cap < 2 or len(out) < 8:
            return []
        while self.cursor + 6 <= len(out):
            j = self.cursor
            if j >= 8192:
                old = tuple(out[j - 8192 : j - 8192 + 4])
                if self.starts.get(old) == j - 8192:
                    del self.starts[old]
            self.starts[tuple(out[j : j + 4])] = j
            self.cursor += 1
        pos = self.starts.get(tuple(out[-4:]))
        if pos is None:
            return []
        start = pos + 4
        matched = 4
        while (
            matched < min(32, start) and out[-matched - 1] == out[start - matched - 1]
        ):
            matched += 1
        if matched < 6:
            return []
        if out[start] != first.item() and (matched < 12 or gap.item() > 1.5):
            return []
        return out[start : start + min(cap, 3 if matched < 10 else 5)]
