"""Regression checks for prompt boundaries, greedy stopping, state and reset."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from service import Session
from decode.resident import Residency


class Fake:
    def __init__(self):
        self.state = [torch.tensor(0)]
        self.pos = 0
        self.lib = SimpleNamespace(restore=self.restore)

    def restore(self, n):
        assert self.state[0].item() == n

    def step(self, token, output=True):
        self.pos += 1
        self.state[0] += 1
        return (
            {3: 34, 4: 888, 5: 35, 6: 1087, 7: 2}.get(self.pos, 123) if output else None
        )

    def reset(self):
        self.state[0].zero_()
        self.pos = 0


def test_cache_metrics():
    cache = Residency.__new__(Residency)
    # Three loads service five missed routes. Both TP ranks see the same IDs.
    cache.stats = [torch.tensor([3, 20, 2, 5]) for _ in range(2)]
    metrics = cache.metrics()
    assert metrics["expert_hit_pct"] == 75
    assert metrics["expert_hits"] == 15 and metrics["expert_requests"] == 20
    assert metrics["expert_loads"] == 3 and metrics["expert_promotions"] == 2
    cache.stats[0].zero_()
    try:
        cache.metrics()
    except RuntimeError as err:
        assert "ranks disagree" in str(err)
    else:
        raise AssertionError("TP divergence went unnoticed")
    cache.stats[1].zero_()
    assert cache.metrics()["expert_hit_pct"] is None
    cache.stats = [t[:3] for t in cache.stats]
    assert cache.metrics() == {}


def test():
    import service

    with TemporaryDirectory() as folder:
        local = Path(folder) / "profile.json"
        assert len(service.load_profile(local)) == 28
        local.write_text('{"5": [1]}')
        try:
            service.load_profile(local)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid placement accepted")
    service.sync = lambda: None
    session = Session.__new__(Session)
    session.model = Fake()
    session.tok = SimpleNamespace(decode=lambda ids: str(ids))
    session.start, session.end, session.eos = 34, 35, 2
    session.prefix = None
    session.encode = lambda txt, effort: list(map(int, txt))
    cold = session.ask("123", reuse=True)
    assert cold["cached"] == 0 and cold["text"] == "[1087]" and cold["finish"] == "eos"
    hot = session.ask("123", reuse=True)
    assert hot["cached"] == 3 and hot["sha256"] == cold["sha256"]
    assert cold["prefix_reuse_pct"] == 0 and hot["prefix_reuse_pct"] == 100
    short = session.ask("123", 2, reuse=True)
    assert short["text"] == "[]" and short["visible_tokens"] == 0
    assert short["reasoning_tokens"] == 1 and short["finish"] == "length"
    assert cold["visible_tokens"] == 1 and cold["reasoning_tokens"] == 1
    session.context = 4
    assert session.ask("123", reuse=True)["output_tokens"] == 1
    session.context = 2048
    assert session.ask("124", reuse=True)["cached"] == 0
    assert session.ask("124", reuse=False)["cached"] == 0
    assert session.prefix is None
    for limit in [0, -5, 2046, True, 2.5]:
        try:
            session.ask("123", limit)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid length accepted")
    print("session checks OK")


if __name__ == "__main__":
    test_cache_metrics()
    test()
