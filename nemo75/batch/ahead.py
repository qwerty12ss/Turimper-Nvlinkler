"""Bounded one-layer expert prefetch. Never change which experts execute."""

import torch
import batch.group as transfer
from engine import pointers, E, PER_MATRIX


class Ahead:
    """Two alternating prefetch regions and one shared on-demand region."""

    def __init__(self, m):
        self.model = m
        self.fraction = getattr(m, "ahead_fraction", 0.35)
        self.layers = list(m.hist)
        self.done = {}
        self.buffers = []
        assert 0 < self.fraction <= 1
        for d in (0, 1):
            count = E - min(pair[d].capacity for pair in m.banks.values())
            kmax = int(count * self.fraction)
            self.buffers.append(
                torch.empty((count + kmax, 2, PER_MATRIX), device=d, dtype=torch.uint8)
            )
            if d not in transfer.streams:
                transfer.streams[d] = torch.cuda.Stream(device=d)
            for j, i in enumerate(self.layers):
                b = m.banks[i][d]
                if not hasattr(b, "ahead_map") or b.ahead_map[0] != (
                    b.slot._version,
                    self.fraction,
                ):
                    cpu = b.slot.cpu()
                    n = E - b.capacity
                    k = int(n * self.fraction)
                    prior = torch.tensor(
                        getattr(m, "prefetch_profile", m.prior)[str(i)]
                    ).masked_fill_(cpu >= 0, -1)
                    ids = prior.argsort(descending=True, stable=True)[:n]
                    mask = torch.zeros(E, dtype=torch.int32)
                    mask[ids[:k]] = 1
                    cpu[ids[:k]] = -(j % 2 * kmax + 1) - torch.arange(
                        k, dtype=torch.int32
                    )
                    cpu[ids[k:]] = -(2 * kmax + 1) - torch.arange(
                        n - k, dtype=torch.int32
                    )
                    if cpu.min() < -len(self.buffers[d]) or cpu.max() >= b.capacity:
                        raise RuntimeError("lookahead address exceeds capacity")
                    off = torch.nn.functional.pad(mask, (1, 0)).cumsum(
                        0, dtype=torch.int32
                    )
                    b.ahead_map = (
                        (b.slot._version, self.fraction),
                        cpu.to(d),
                        cpu,
                        off,
                        1 - mask,
                    )
            transfer.streams[d].wait_stream(torch.cuda.current_stream(d))
        self.begin(0)

    def begin(self, j):
        i = self.layers[j]
        for d, b in enumerate(self.model.banks[i]):
            _, slot, slots, off, missing = b.ahead_map
            scratch = self.buffers[d]
            b.prefill_scratch = scratch
            b.fetched = True
            b.remaining = missing if self.fraction < 1 else None
            stream = transfer.streams[d]
            with torch.cuda.stream(stream):
                # This rank cannot read new slots until the DMA has finished.
                # Schedule those copies in layer order, before its cold rows.
                pending = getattr(self.model, "pending_growth", None)
                if pending and b in pending:
                    from decode.elastic import fill

                    fill(b, pending[b])
                    self.model.experts_streams[d].wait_stream(stream)
                    del pending[b]
                last = self.done.get((d, j % 2))
                if last is not None:
                    stream.wait_event(last)
                src = pointers([b.host, b.payload, b.scales, slot])
                scratch.record_stream(stream)
                transfer.call(
                    transfer.library("group75").fetch_dma, src, off, slots, scratch
                )

    def advance(self, i):
        j = self.layers.index(i)
        for d, b in enumerate(self.model.banks[i]):
            self.done[d, j % 2] = self.model.experts_streams[d].record_event()
            b.fetched = False
        if j + 1 < len(self.layers):
            self.begin(j + 1)

    def finish(self):
        for pair in self.model.banks.values():
            for b in pair:
                b.fetched = False
                b.prefill_scratch = None
