"""Both DMA plans must follow layer execution order even with sorted file names."""

from types import SimpleNamespace
import torch
from batch.slots import prepare
from engine import E


def test():
    torch.manual_seed(75)
    layers = [5, 7, 9, 11, 13, 15, 17, 19]
    m = SimpleNamespace(hist=dict.fromkeys(layers), prior={}, banks={})
    for i in sorted(layers, key=str):
        n = 220 + 11 * i
        row = torch.full((E,), -1, dtype=torch.int32)
        row[torch.randperm(E)[:n]] = torch.arange(n, dtype=torch.int32)
        m.banks[i] = [SimpleNamespace(slot=row.to(d), capacity=n) for d in (0, 1)]
        m.prior[str(i)] = torch.randint(0, 20, (E,)).tolist()
    assert list(m.banks) != layers
    for fraction in (None, 0.08, 0.14, 0.2, 0.3, 1):
        prepare(m, fraction)
        for j, i in enumerate(layers):
            for d, bank in enumerate(m.banks[i]):
                slots = bank.slot.cpu()
                if fraction is None:
                    expected = torch.where(
                        slots < 0, -(slots < 0).cumsum(0, dtype=torch.int32), slots
                    )
                    assert torch.equal(expected, bank.staging[1].cpu())
                    continue
                count = E - bank.capacity
                k = int(count * fraction)
                width = int(
                    max(E - pair[0].capacity for pair in m.banks.values()) * fraction
                )
                priority = torch.tensor(m.prior[str(i)]).masked_fill_(slots >= 0, -1)
                ids = priority.argsort(descending=True, stable=True)[:count]
                slots[ids[:k]] = -(j % 2 * width + 1) - torch.arange(
                    k, dtype=torch.int32
                )
                slots[ids[k:]] = -(2 * width + 1) - torch.arange(
                    count - k, dtype=torch.int32
                )
                _, gpu, cpu, offsets, missing = bank.ahead_map
                assert torch.equal(gpu.cpu(), slots) and torch.equal(cpu, slots)
                assert torch.equal(offsets.diff(), 1 - missing)
                assert (missing[ids[:k]] == 0).all() and (missing[ids[k:]] == 1).all()
                assert int(offsets[-1]) == k
    m.banks[5][1].slot.fill_(-1)
    try:
        prepare(m, 0.2)
    except RuntimeError as err:
        assert "disagree" in str(err)
    else:
        raise AssertionError("different rank maps accepted")
    print("TP placement and DMA parity OK")


if __name__ == "__main__":
    test()
