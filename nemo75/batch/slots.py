"""Plan the two identical expert maps together, once per prompt."""

import torch
from engine import E


def prepare(m, fraction=None):
    """Snapshot only between requests. Native decoding can mutate the live map."""
    layers = list(m.hist)  # DMA parity must follow execution, not file loading order.
    banks = [m.banks[i] for i in layers]
    capacities = torch.tensor([p[0].capacity for p in banks], dtype=torch.int32)
    # Both ranks use the same integer replacement order, but check independently
    # before deriving DMA addresses from a common map.
    left, right = [torch.stack([p[d].slot for p in banks]).cpu() for d in (0, 1)]
    if not torch.equal(left, right):
        raise RuntimeError("TP ranks disagree on active experts")
    cold = left < 0
    count = E - capacities
    if not torch.equal(cold.sum(1), count) or (left >= capacities[:, None]).any():
        raise RuntimeError("invalid active expert count or address")
    if fraction is None:
        slot = torch.where(cold, -cold.cumsum(1, dtype=torch.int32), left)
    else:
        if not 0 < fraction <= 1:
            raise ValueError("invalid transfer fraction")
        source = getattr(m, "prefetch_profile", m.prior)
        priority = torch.tensor([source[str(i)] for i in layers])
        ids = priority.masked_fill_(~cold, -1).argsort(
            dim=1, descending=True, stable=True
        )
        rank = torch.empty_like(left)
        rank.scatter_(1, ids, torch.arange(E, dtype=torch.int32).expand_as(left))
        k = (count.double() * fraction).int()[:, None]
        kmax = int(k.max())
        mask = rank < k
        parity = torch.arange(len(banks), dtype=torch.int32)[:, None] % 2
        offset = rank + torch.where(mask, parity * kmax, 2 * kmax - k)
        slot = torch.where(cold, -offset - 1, left)
        off = torch.nn.functional.pad(mask, (1, 0)).cumsum(1, dtype=torch.int32)
        missing = (~mask).int()
        if int(slot.min()) < -int(count.max()) - kmax:
            raise RuntimeError("invalid DMA offset")
    for d in (0, 1):
        device = slot.to(d)
        if hasattr(m, "experts_streams"):
            m.experts_streams[d].wait_stream(torch.cuda.current_stream(d))
        for j, pair in enumerate(banks):
            bank = pair[d]
            if fraction is None:
                bank.staging = (bank.slot._version, device[j], slot[j])
            else:
                bank.ahead_map = (
                    (bank.slot._version, fraction),
                    device[j],
                    slot[j],
                    off[j],
                    missing[j],
                )
