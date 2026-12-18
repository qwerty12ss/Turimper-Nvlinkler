"""Re-use active pages of the final prompt chunk without any extra PCIe fetch."""

import torch
from engine import E


def promote(m, layer, ids, offsets):
    cache = m.residency
    if not cache or offsets is None:
        return
    banks = m.banks[layer]
    b = banks[0]
    if b.prefill_scratch is None:
        return
    table = b.ahead_map[2] if b.fetched else b.staging[2]
    active = offsets.diff() > 0
    tail = torch.bincount(ids[-32:].flatten().cpu(), minlength=E).int()
    score = cache.prior[layer] + cache.tail_weight * tail
    cache.initial[layer] = score
    resident = table >= 0
    eligible = score.masked_fill(~(resident | active), -1)
    target = eligible.argsort(descending=True, stable=True)[: b.capacity]
    wanted = torch.zeros(E, dtype=torch.bool)
    wanted[target] = True
    victims = (resident & ~wanted).nonzero().flatten()
    if not len(victims):
        return
    incoming = (wanted & ~resident).nonzero().flatten()
    assert active[incoming].all() and len(incoming) == len(victims)
    source = (-1 - table[incoming]).tolist()
    dest = table[victims].tolist()
    updated = table.masked_fill(~resident, -1)
    updated[incoming] = table[victims]
    updated[victims] = -1
    cache.promotions += len(incoming)
    for d, bank in enumerate(banks):
        slots = bank.ahead_map[2] if bank.fetched else bank.staging[2]
        if not torch.equal(slots, table):
            raise ValueError("two different expert placements")
        with torch.cuda.stream(m.experts_streams[d]):
            for x, y in zip(source, dest):
                bank.at(y).copy_(bank.prefill_scratch[x])
            bank.slot.copy_(updated, non_blocking=True)
