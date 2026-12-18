"""Small CPU checks of pointer restoration and hysteresis, independent of weights."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from batch.index import Index
from decode.mirror import Mirror
from decode.propose import Proposer


def test():
    # No extra mirror allocation on 256K or on the legacy split below 448K.
    for n, cut in [
        (3840, 0),
        (114688, 49152),
        (163840, 65536),
        (262144, 98304),
        (458751, 98304),
        (458752, 196608),
        (491519, 196608),
        (491520, 229376),
        (524287, 229376),
    ]:
        assert Mirror.partition(n) == cut and cut < n and not cut % 256
    # Omit projections for the cursor-only index.
    idx = Index.__new__(Index)
    idx.limit, idx.rank = 0, "cpu"
    idx.table = torch.empty(2, dtype=torch.int64)
    idx.reserve(12345, 0)
    assert idx.limit == 16384
    idx.keys[:7].fill_(9)
    idx.reserve(17000, 7)
    assert idx.limit == 32768 and torch.all(idx.keys[:7] == 9)
    idx.reserve(7000, 0)
    assert idx.limit == 32768
    idx.reserve(131073, 0)
    assert idx.limit > 131072
    idx.reserve(131072, 8)
    assert idx.limit > 131072
    idx.reserve(131072, 0)
    assert idx.limit == 131072
    original = idx.table.clone()
    p = Proposer.__new__(Proposer)
    p.m = SimpleNamespace(pos=129025, indices={5: idx})
    p.index = idx
    p.skipped = 0
    p.v = SimpleNamespace(width=3)
    calls = []
    p.lib = SimpleNamespace(propose=lambda *args: calls.append(args))
    with patch.object(torch.cuda, "synchronize"):
        for fail in (True, False):
            try:
                with p.window(2047):
                    assert (idx.table != original).all()
                    p.suggest(10, 0, 1)
                    assert calls[-1] == (1536, 10, 0, 1)
                    if fail:
                        raise InterruptedError
            except InterruptedError:
                assert fail
            assert torch.equal(idx.table, original) and not p.skipped
            p.suggest(10, 0, 1)
            assert calls[-1] == (129024, 10, 0, 1)
    print("index growth and draft restoration OK")


if __name__ == "__main__":
    test()
