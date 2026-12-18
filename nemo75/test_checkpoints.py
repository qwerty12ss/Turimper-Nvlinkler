"""Tail edits must not discard the entire history at stride boundaries."""
from batch.session import checkpoints


def check():
    n = 520192
    cuts, saved = checkpoints(n, 0, {}, True)
    assert len(cuts) == 10 and not saved
    saved.update(cuts)
    for j in range(1500):
        old = saved
        valid = n - (3 if j % 5 == 4 else 1)
        cached = max(p for p in old if p <= valid)
        assert cached > n - 270, (n, cached)
        n += 1
        cuts, saved = checkpoints(n, cached, old, True)
        assert set(saved) <= set(old)
        assert all(p <= cached for p in saved)
        assert all(cached < p < n for p in cuts)
        assert list(cuts) == sorted(cuts)
        saved.update(cuts)
        assert n - 1 in saved and len(saved) <= 11
        assert min(saved) <= 65536
    for n in (1, 2, 20, 511, 512, 2048, 4096, 32767, 32768, 524287):
        cuts, _ = checkpoints(n, 0, {}, True)
        assert all(0 < p < n for p in cuts)
        assert n == 1 or n - 1 in cuts
        assert len(cuts) <= 10
    print("checkpoint retention and stride changes OK")


if __name__ == "__main__":
    check()
