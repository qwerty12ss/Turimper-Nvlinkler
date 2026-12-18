"""CPU checks for bounded, request-private continuations and greedy rejection."""

from types import SimpleNamespace
from unittest.mock import patch, Mock

import torch

from decode.repeat import Continuations
from decode.runtime import Speculation


def test_bounds():
    seq = list(range(24))
    idx = Continuations()
    low, high = torch.tensor(0.3), torch.tensor(9.0)
    out = seq + seq[:6]
    assert idx.find(out, 5, torch.tensor(6), high) == [6, 7, 8]
    assert not idx.find(out, 5, torch.tensor(12), low)
    out += seq[6:12]
    assert not idx.find(out, 5, torch.tensor(20), high)
    assert idx.find(out, 5, torch.tensor(20), low) == seq[12:17]
    assert idx.find(out, 2, torch.tensor(12), high) == [12, 13]
    assert not idx.find(out, 1, torch.tensor(12), high)
    assert not Continuations().find(seq[:12], 5, torch.tensor(12), high)
    out += list(range(100, 9200)) + seq[:12]
    assert not idx.find(out, 5, torch.tensor(12), high)
    assert len(idx.starts) <= 8192


def test_integration():
    # The answer repeats a prefix and then branches. A lookup matches the
    # first token but disagrees on the second, so no later row may commit.
    prefix = list(range(20))
    truth = prefix + prefix[:13] + [35, 36, 37, 38, 39, 40, 41, 42, 43]
    for cap in range(1, 6):
        spec = Speculation.__new__(Speculation)
        spec.threshold, spec.next_threshold, spec.dynamic = 2.5, 0.75, True
        spec.model = m = SimpleNamespace(
            residency=None, pos=0, step=lambda x: truth[m.pos + 1]
        )
        spec.verifier = v = SimpleNamespace(
            width=6,
            tokens=torch.empty(6, dtype=torch.int32),
            host_ids=torch.full((12,), -1, dtype=torch.int32),
        )

        def suggest(token, row, steps):
            assert token == truth[m.pos]
            v.tokens[0] = token
            v.tokens[1:] = torch.tensor((truth[m.pos + 1 :] + [99] * 5)[:5])

        def verify(width, pos):
            assert width <= cap + 1 and pos + width < len(truth)
            v.host_ids[:width] = torch.tensor(truth[pos + 1 : pos + width + 1])
            v.host_ids[6 : 6 + width] = v.tokens[:width]

        def commit(n):
            assert v.tokens[:n].tolist() == truth[m.pos : m.pos + n]
            m.pos += n

        spec.draft = SimpleNamespace(
            start_request=lambda: None,
            suggest=suggest,
            result=torch.zeros(5),
            extend=lambda _: None,
        )
        m.lib = SimpleNamespace(verify_at=verify)
        v.commit = commit
        out = [truth[0]]
        with patch.object(torch.cuda, "current_stream", return_value=Mock()):
            r = spec.decode(out, len(truth), -1, cap, "cost", True)
        assert out == truth
        if cap >= 2:
            assert r["mtp_lookup_windows"] > 0
            assert 0 < r["mtp_lookup_accepted"] < r["mtp_lookup_proposed"]
        else:
            assert r["mtp_lookup_windows"] == 0
        assert r["proposals"] <= r["mtp_generated"] <= cap * r["windows"]


if __name__ == "__main__":
    test_bounds()
    test_integration()
    print("continuations and native ID commit OK")
