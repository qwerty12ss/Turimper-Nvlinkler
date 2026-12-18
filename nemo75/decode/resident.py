"""Bounded integer-frequency cache. No changes to routes or trained weights."""

import torch
from engine import SHAPE, K, PER_MATRIX, sync


class Residency:
    def __init__(self, m, base, width=5, boost=128):
        self.m = m
        self.width = width
        self.work = [
            (
                torch.empty(4096, device=d, dtype=torch.uint8),
                torch.empty((width * K, 2, PER_MATRIX), device=d, dtype=torch.uint8),
            )
            for d in (0, 1)
        ]
        counters = m.lib.policy_counters() if hasattr(m.lib, "policy_counters") else 3
        self.stats = [
            torch.zeros(counters, device=d, dtype=torch.int32) for d in (0, 1)
        ]
        self.tail_weight = 0
        self.period = 0
        self.boost = boost
        self.prior = {i: torch.tensor(base[str(i)], dtype=torch.int32) for i in m.hist}
        self.base = torch.stack(list(self.prior.values()))
        self.initial = {}
        self.maps = [self.base.to(d) for d in (0, 1)]
        self.start = [x.clone() for x in self.maps]
        self.scores = {i: [x[j] for x in self.maps] for j, i in enumerate(m.hist)}
        ordinal = 0
        for i, k in enumerate(SHAPE):
            if k == "E":
                continue
            if i in m.banks:
                scores = self.scores[i]
                for d in (0, 1):
                    m.lib.set_policy(
                        ordinal, d, scores[d], self.stats[d], boost, *self.work[d]
                    )
            ordinal += 1
        self.before_prefill()
        sync()

    def before_prefill(self):
        self.initial.clear()
        self.promotions = 0
        for banks in self.m.banks.values():
            for bank in banks:
                if hasattr(bank, "staging"):
                    del bank.staging
                if hasattr(bank, "ahead_map"):
                    del bank.ahead_map
                bank.fetched = False

    def init_scores(self, base, weight=16, exact=False):
        if exact:
            score = self.base
        elif len(self.initial) == len(self.scores):
            score = torch.stack([self.initial[i] for i in self.scores])
        else:
            hist = torch.stack([self.m.hist[i].cpu() for i in self.scores])
            score = self.base + (hist * weight).int()
        for d in (0, 1):
            self.maps[d].copy_(score.clamp_max(1_000_000))
            if self.period:
                self.start[d].copy_(self.maps[d])
            self.stats[d].zero_()
        sync()

    def age(self):
        for scores, start in zip(self.maps, self.start):
            counts = (scores - start) // (self.boost * 2)
            scores.copy_(start + counts * self.boost)
        sync()

    def metrics(self):
        # The two TP ranks execute the same routes. Count each route once.
        if self.stats[0].numel() != 4:
            return {}
        counts = self.stats[0].tolist()
        if counts != self.stats[1].tolist():
            raise RuntimeError("TP ranks disagree on expert cache counters")
        loads, requests, promotions, misses = counts
        if not 0 <= promotions <= loads <= misses <= requests:
            raise RuntimeError("inconsistent expert cache counters")
        hits = requests - misses
        return dict(
            expert_requests=requests,
            expert_hits=hits,
            expert_loads=loads,
            expert_promotions=promotions,
            expert_hit_pct=round(100 * hits / requests, 3) if requests else None,
        )

    def check(self, weights=False):
        for i, pair in self.m.banks.items():
            assert torch.equal(pair[0].slot.cpu(), pair[1].slot.cpu()), i
            for b in pair:
                slot = b.slot.cpu()
                ids = (slot >= 0).nonzero().flatten()
                assert torch.equal(slot[ids].sort().values, torch.arange(b.capacity)), i
                if weights:
                    for idx in ids[::59]:
                        assert torch.equal(b.at(int(slot[idx])).cpu(), b.host[idx])
        assert torch.equal(self.stats[0].cpu(), self.stats[1].cpu())
        return self.stats[0][:3].cpu().tolist()
