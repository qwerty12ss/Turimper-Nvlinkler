"""Request-local marginal latency model for greedy MTP on two SM75 GPUs."""

from bisect import bisect_right

# Initial conditional match rates by proposal position and draft logit gap.
# They only choose how much work to attempt. Every ID still comes from target.
EDGES = (0.5, 1, 1.5, 2.5, 4, 6, 9, 13)
MATCH = (
    (0.30, 0.36, 0.44, 0.54, 0.71, 0.84, 0.94, 0.98, 0.99),
    (0.22, 0.29, 0.36, 0.48, 0.67, 0.82, 0.91, 0.94, 0.96),
    (0.16, 0.22, 0.32, 0.40, 0.54, 0.67, 0.73, 0.78, 0.82),
    (0.12, 0.17, 0.24, 0.33, 0.45, 0.54, 0.61, 0.65, 0.70),
    (0.09, 0.12, 0.18, 0.24, 0.33, 0.42, 0.48, 0.52, 0.55),
)


class CostPolicy:
    def __init__(self, pos, cap):
        self.cap = cap
        # Interpolate starting costs (ms) and then update from synchronous
        # target timings. Costs include the final greedy row.
        x = min(1.0, pos / 520192)
        self.verify = [
            a + x * (b - a)
            for a, b in zip(
                (12.8, 14.3, 16.3, 18.3, 21.3), (15.55, 19.15, 22.75, 25.75, 31.0)
            )
        ]
        self.tokens = 1.9
        self.ms = 14.6 + 5.2 * x
        self.draft = 0.62
        # Later positions on large inputs have higher uncertainty. Start
        # between the short and long calibration traces, then learn per request.
        self.bias = [0.0, 0.0, 0.07 * x, 0.11 * x, 0.12 * x]
        self.windows = 0
        self.last = (0, 0)
        self.misses = 0.015 + 0.03 * x
        self.cache_penalty = 0.0

    def sample_misses(self, p):
        # The target already synchronizes on commit. Sample only one TP rank
        # and only every 32 windows. Keep promotion counts out of the miss rate.
        residency = getattr(getattr(p, "m", None), "residency", None)
        if residency is None or residency.stats[0].numel() != 4:
            return
        _, refs, _, misses = residency.stats[0].tolist()
        prev, missed = self.last
        self.last = refs, misses
        if refs > prev:
            fraction = (misses - missed) / (refs - prev)
            # Charge only a transient increase. Sustained stalls already
            # contribute to the measured per-depth verification times.
            self.cache_penalty = min(0.7, max(0.0, (fraction - self.misses) * 25))
            self.misses += 0.4 * (fraction - self.misses)

    def choose(self, p, remaining):
        if self.windows and not self.windows % 32:
            self.sample_misses(p)
        maximum = min(self.cap, remaining - 1)
        self.prob = []
        depth = 1
        extra = 0
        chain = 1.0
        rate = self.tokens / self.ms
        while True:
            i = depth - 1
            gap = p.result[i].item()
            chance = MATCH[i][bisect_right(EDGES, gap)]
            self.prob.append(chance)
            chain *= min(0.995, max(0.04, chance + self.bias[i]))
            # Once drafted, its production cost is sunk. Do not spend a
            # target row if even that remaining cost is too high.
            if i and chain < rate * self.delta(i):
                depth -= 1
                break
            if depth >= maximum:
                break
            # Forecast the next conditional match before its gap is known.
            next_chance = (
                (0.47, 0.46, 0.39, 0.33)[i] + 0.022 * min(11.0, gap) + self.bias[depth]
            )
            benefit = chain * min(0.95, max(0.05, next_chance))
            cost = self.draft + self.delta(depth)
            if benefit <= rate * cost:
                break
            p.extend(depth)
            extra += 1
            depth += 1
        self.produced = extra + 1
        return depth, extra

    def delta(self, i):
        return max(0.7, self.verify[i] - self.verify[i - 1]) + self.cache_penalty

    def observe(self, depth, row, draft, verify, commit):
        self.windows += 1
        # Do not train on the first graph instantiation or on long stalls.
        index = depth - 1
        prediction = self.verify[index]
        cost = 1000 * (verify + commit)
        if 0.6 * prediction < cost < 1.5 * prediction:
            self.verify[index] += 0.075 * (cost - prediction)
            self.ms += 0.05 * (1000 * draft + cost - self.ms)
            self.tokens += 0.05 * (row + 1 - self.tokens)
        if self.produced > 1:
            estimate = (1000 * draft - 0.78) / (self.produced - 1)
            if 0.25 < estimate < 1.4:
                self.draft += 0.05 * (estimate - self.draft)
        # Match probabilities are conditional on *all* earlier guesses
        # matching. Rows behind the first mismatch supply no evidence.
        for i in range(min(row + 1, depth)):
            residual = int(row > i) - self.prob[i]
            self.bias[i] = min(0.20, max(-0.20, 0.94 * self.bias[i] + 0.06 * residual))
