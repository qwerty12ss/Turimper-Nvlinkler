"""Grow the immutable expert working set in memory otherwise used by long KV."""

import torch
from engine import E, PER_MATRIX, sync
from decode.layout import capacities


def table(bank):
    bank.addresses = torch.zeros(E, device=bank.rank, dtype=torch.int64)
    bank.addresses.indirect = True
    bank.addresses[: bank.capacity].copy_(locations(bank.hot))
    bank.extents = {}


def locations(data):
    return torch.arange(len(data), dtype=torch.int64) * data.stride(0) + data.data_ptr()


def resize(m, average, pending=None):
    """Call between requests only. Keep both the base and graph addresses fixed."""
    if average == m.resident_average:
        return
    if not m.elastic or not m.base_slots <= average <= E:
        raise ValueError("invalid dynamic expert capacity")
    sync()
    m.residency.before_prefill()
    if not hasattr(m, "tiers"):
        m.tiers = [m.base_slots]
    if average < m.resident_average:
        # Forget only the pages that can no longer be addressed. Slots
        # retained from earlier tiers may contain newly promoted experts.
        while m.tiers[-1] > average:
            top = m.tiers.pop()
            for banks in m.banks.values():
                for bank in banks:
                    if top not in bank.extents:
                        continue
                    bank.capacity = bank.extents.pop(top)[0]
                    bank.slot.masked_fill_(bank.slot >= bank.capacity, -1)
                    bank.addresses[bank.capacity :].zero_()
        m.resident_average = m.tiers[-1]
        sync()
        torch.cuda.empty_cache()
    if average == m.resident_average:
        return
    # Standard capacities build on one another. A transition from 336 to
    # 320 or 312 then needs no host-to-device expert copies.
    for target in sorted(set(getattr(m, "slot_targets", ())) | {average}):
        if m.resident_average < target <= average:
            grow(m, target, pending)


def grow(m, average, pending=None):
    caps = capacities(m.prior, average, tilt=2.0)
    count = sum(caps.values()) - m.resident_average * len(caps)
    staging = [
        torch.empty((count, 2, PER_MATRIX), device=d, dtype=torch.uint8) for d in (0, 1)
    ]
    pos = 0
    updates = []
    for i, banks in m.banks.items():
        base = banks[0].capacity
        n = caps[i] - base
        assert n >= 0
        if not n:
            continue
        old = banks[0].slot.cpu()
        priority = torch.tensor(
            getattr(m, "prefetch_profile", m.prior)[str(i)]
        ).masked_fill_(old >= 0, -1)
        ids = priority.argsort(descending=True, stable=True)[:n]
        assert (old[ids] < 0).all()
        old[ids] = torch.arange(base, base + n, dtype=torch.int32)
        for bank in banks:
            extra = staging[bank.rank][pos : pos + n]
            updates.append((bank, extra, old, ids.tolist()))
        pos += n
    assert pos == count
    # Alternate devices so both copy engines can load each layer at once.
    for bank, extra, slots, ids in updates:
        if pending is None:
            fill(bank, [(extra, ids)])
        else:
            pending.setdefault(bank, []).append((extra, ids))
    sync()
    for bank, extra, slots, _ in updates:
        base = bank.capacity
        bank.extents[average] = (base, extra)
        bank.capacity += len(extra)
        bank.addresses[base : bank.capacity].copy_(locations(extra))
        bank.slot.copy_(slots)
    m.tiers.append(average)
    m.resident_average = average
    sync()


def fill(bank, segments):
    for extra, ids in segments:
        for j, e in enumerate(ids):
            extra[j].copy_(bank.host[e], non_blocking=True)
