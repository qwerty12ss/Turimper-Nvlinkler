"""CPU checks for bounded variable-depth speculation and exact greedy acceptance."""

from types import SimpleNamespace

import torch

from decode.runtime import Speculation


def sample(cap, budget, guesses, margins, eos=15, policy="margin"):
    spec = Speculation.__new__(Speculation)
    spec.threshold, spec.next_threshold, spec.dynamic = 2.5, 0.75, True
    # Greedy target always emits the next integer. Catch accidental commits of
    # a matching suffix after a rejected token, even when counts look plausible.
    target = SimpleNamespace(residency=None, pos=0, step=lambda x: x + 1)
    verifier = SimpleNamespace(width=6, tokens=torch.zeros(6, dtype=torch.int32))

    def verify(width, pos):
        assert 2 <= width <= cap + 1 and pos + width <= budget - 1
        verifier.logits = torch.eye(16)[pos + 1 : pos + width + 1]

    def commit(n):
        assert 0 < n <= verifier.pending
        target.pos += n

    target.lib = SimpleNamespace(verify_at=verify)
    verifier.commit = commit

    def suggest(token, row, steps):
        assert token == target.pos and steps == 1
        verifier.tokens[1:] = torch.tensor(guesses) + token

    draft = SimpleNamespace(
        start_request=lambda: None,
        suggest=suggest,
        extend=lambda j: None,
        result=torch.tensor(margins),
    )
    spec.model, spec.draft, spec.verifier = target, draft, verifier
    out = [0]
    r = spec.decode(out, budget, eos, cap, policy, profile=True)
    assert len(r["mtp_profile"]) == r["windows"]
    assert r["proposals"] <= r["mtp_generated"] <= cap * r["windows"]
    assert out == list(range(min(budget, eos + 1)))
    assert r["proposals"] == sum(r["mtp_proposed_at"])
    assert r["accepted"] == sum(r["mtp_accepted_at"])
    return r


def test():
    ok = [1, 2, 3, 4, 5]
    high = [8.0] * 5
    for cap in range(1, 6):
        for limit in range(1, 16):
            for bad in range(6):
                guess = ok.copy()
                if bad < 5:
                    guess[bad] = 0
                for policy in ("margin", "cost"):
                    r = sample(cap, limit, guess, high, policy=policy)
                    if bad < cap:
                        assert not any(r["mtp_accepted_at"][bad:])
    assert sample(5, 7, ok, high)["mtp_accepted_at"] == [1] * 5
    assert sample(5, 7, ok, high, eos=3)["accepted"] == 2
    assert sample(5, 7, ok, [8, 8, 0, 8, 8])["mtp_proposed_at"] == [2, 2, 0, 0, 0]
    assert sample(5, 7, ok, [0] * 5)["proposals"] == 3
    from decode.cost import CostPolicy

    cheap = CostPolicy(3840, 5)
    expensive = CostPolicy(3840, 5)
    expensive.verify[1] = 30.0
    p = SimpleNamespace(result=torch.tensor([10.0] * 5), extend=lambda _: None)
    assert cheap.choose(p, 7)[0] > expensive.choose(p, 7)[0] == 1
    assert cheap.choose(p, 2) == (1, 0)
    previous = cheap.bias.copy()
    cheap.observe(1, 0, 0.001, 0.012, 0.0001)
    assert cheap.bias[0] < previous[0] and cheap.bias[1:] == previous[1:]
    p.m = SimpleNamespace(
        residency=SimpleNamespace(stats=[torch.tensor([8, 100, 2, 10])])
    )
    cheap.sample_misses(p)
    assert cheap.cache_penalty > 0
    p.m.residency.stats[0][1] += 100
    cheap.sample_misses(p)
    assert cheap.cache_penalty == 0
    print("MTP limits, greedy prefix, fallback and EOS OK")


if __name__ == "__main__":
    test()
