"""Private prefix cache. Reuse append-only KV and checkpoint recurrent state."""

from dataclasses import dataclass

import torch

from batch.index import reserve
from batch.prefill import prefill
from engine import K, PER_MATRIX, SHAPE, E, sync
from service import Session


@dataclass
class Prefix:
    ids: list
    states: dict
    first: int
    boundaries: dict
    logits: object
    request: tuple | None = None


def common_length(a, b):
    # Equal blocks compare in native code. Look at individual IDs only in
    # the first block containing an edit.
    n = min(len(a), len(b))
    for j in range(0, n, 4096):
        end = min(n, j + 4096)
        if a[j:end] != b[j:end]:
            return next(i for i in range(j, end) if a[i] != b[i])
    return n


def checkpoints(n, cached, saved, tail=False):
    """Keep earlier valid checkpoints even when the new stride changes."""
    stride = max(512, ((n + 4095) // 4096) * 512)
    points = set(range(stride, n - 1, stride)) | {n - 1}
    if tail and n >= 32768:
        # Keep a close checkpoint for template/BPE changes, and a second one
        # for edits inside the last paragraph. Bound storage across appends.
        points.update((n - 9, n - 257))
    cuts = {p: {} for p in sorted(points) if cached < p}
    keep = set()
    for p in points:
        if p <= cached:
            prior = max((k for k in saved if k <= p), default=0)
            if prior:
                keep.add(prior)
    if cached and n - cached <= 13 and tail:
        keep.add(cached)
    return cuts, {p: saved[p] for p in keep}


class BatchedSession(Session):
    context = 262144
    chunk = 4096

    def __init__(self, m, spec_limit=0):
        super().__init__(m)
        k = 0
        self.recurrent = {}
        for i, kind in enumerate(SHAPE):
            if kind == "E":
                continue
            if kind == "M":
                self.recurrent[i] = m.refs[k + 18 : k + 20]
            k += 21
        self.residency = getattr(m, "residency", None)
        self.spec_limit = spec_limit
        self.request_depth = None
        self.request_policy = "margin"
        self.request_profile = False
        self.request_cut = None
        self.ahead_limit = 65536
        self.ahead_min = 1023
        self.prefetch_fraction = 0.2
        self.auto_slots = None
        self.defer_growth = False
        self.split_index = False
        self.wave_order = None
        self.wave_chunk = 4096
        self.mid_chunk = None
        self.windowed_mtp = False
        self.restore_slots = 0
        self.extended_slots = 0
        self.decode_slots = 0
        self.batch_maps = False
        self.spec = None
        if spec_limit:
            self.enable_draft()

    def enable_draft(self):
        from decode.runtime import Speculation

        if not self.spec:
            self.spec = Speculation(self.model)

    def snapshot(self):
        return {i: (c.clone(), r.clone()) for i, (c, r) in self.recurrent.items()}

    def restore(self, state, length):
        for i, (c, r) in self.recurrent.items():
            a, b = state[i]
            c.copy_(a)
            r.copy_(b)
        self.model.lib.restore(length)
        self.model.pos = length

    def decode(self, out, limit):
        if self.spec and self.request_depth != 0:
            args = (out, limit, self.eos)
            if self.request_depth is not None:
                args += (self.request_depth,)
            if self.request_profile or self.request_policy != "margin":
                if self.request_depth is None:
                    args += (None,)
                args += (self.request_policy, self.request_profile)
            if self.windowed_mtp and self.model.pos >= 196608 and 3 <= limit <= 8192:
                with self.spec.draft.window(limit):
                    return self.spec.decode(*args)
            return self.spec.decode(*args)
        return super().decode(out, limit)

    def grow_decode_cache(self):
        """Use only the residual budget after the verifier and the mirror are live."""
        m = self.model
        if not self.decode_slots or m.resident_average >= self.decode_slots:
            return
        from decode.elastic import resize

        # Extra pages are optional. Small tiers tolerate a fragmented allocator.
        # Keep room on both ranks for graph construction and the draft window.
        sync()
        torch.cuda.empty_cache()
        page = len(m.banks) * 2 * PER_MATRIX
        margin = 288 * 2**20
        for slots in (288, 296, 300, 304):
            if not m.resident_average < slots <= self.decode_slots:
                continue
            available = min(torch.cuda.mem_get_info(d)[0] for d in (0, 1))
            if (slots - m.resident_average) * page + margin > available:
                break
            before = m.resident_average
            try:
                resize(m, slots)
            except torch.cuda.OutOfMemoryError:
                # The two staging buffers are allocated before slot publication.
                resize(m, before)
                torch.cuda.empty_cache()
                break

    def prompt(self, tokens, reuse, limit):
        self.model.pending_growth = {}
        try:
            return self._prompt(tokens, reuse, limit)
        except Exception:
            sync()
            if self.model.pending_growth:
                from decode.elastic import fill

                for bank, segments in self.model.pending_growth.items():
                    fill(bank, segments)
                sync()
                self.model.pending_growth.clear()
            raise
        finally:
            self.model.promote = False
            for pair in self.model.banks.values():
                for b in pair:
                    b.prefill_scratch = None
                    b.fetched = False

    def _prompt(self, tokens, reuse, limit):
        m = self.model
        n = len(tokens)
        prev = self.prefix if reuse else None
        self.prefix = None
        if self.residency:
            self.residency.before_prefill()
            m.clear_hist()
        if n + limit > self.spec_limit and self.spec:
            self.spec.close()
            self.spec = None
        cached = 0
        saved = {}
        exact = False
        boundaries = {}
        if prev is not None:
            lcp = n if tokens is prev.ids else common_length(prev.ids, tokens)
            exact = lcp == n == len(prev.ids)
            # A final row processed by the decode GEMV is reusable only
            # for an exact match. Earlier boundaries always use prefill.
            saved = {
                p: v
                for p, v in prev.states.items()
                if p <= lcp and (p < min(n, len(prev.ids)) or exact)
            }
            cached = max(saved, default=0)
            if cached:
                self.restore(saved[cached], cached)
        if not cached:
            prev = None
            m.reset()
        cut = self.spec.mirror.partition(n) if self.spec and self.split_index else 0
        if self.spec:
            if self.request_cut is not None and n >= 458752 and self.split_index:
                cut = self.request_cut
            self.spec.mirror.prepare(cut)
        if self.spec and n + limit > 98304 and n - cached > 13:
            self.spec.draft.unload_experts()
        # Retained oversized KV from an edited document still consumes memory.
        # Shrink the expert tier before increasing the KV allocation.
        jumbo = self.extended_slots and (
            n + limit > 262144
            or (cached and any(i.limit > 262144 for i in m.indices.values()))
        )
        restore_slots = self.extended_slots if jumbo else self.restore_slots
        tiny = (
            jumbo
            and self.decode_slots
            and self.batch_maps
            and self.residency
            and not self.residency.tail_weight
            and cached
            and n - cached <= 13
        )
        if self.auto_slots:
            from decode.elastic import resize

            small, medium, *compact = self.auto_slots
            m.slot_targets = self.auto_slots
            target = m.base_slots
            if self.extended_slots:
                m.slot_targets += (self.extended_slots, 304)
                if not jumbo:
                    target = 304
            if jumbo:
                # A warm match needs no staging space. Grow or edit KV only
                # after returning the opportunistic pages to the allocator.
                if (tiny or (exact and self.decode_slots)) and all(
                    idx.limit >= n + limit for idx in m.indices.values()
                ):
                    target = m.resident_average
                elif n - cached <= 13:
                    target = restore_slots
            else:
                if n + limit <= 32768:
                    target = max(target, medium)
                elif restore_slots and n - cached <= 13:
                    target = max(target, restore_slots)
                if n + limit <= 8192:
                    target = max(target, small)
                # A 4K prefill fits the compact tier on the two 22 GiB ranks.
                # Larger batches retain more space for scratch and attention.
                compact_limit = 4096 if self.decode_slots else 2048
                if compact and n <= compact_limit and n + limit <= 8192:
                    target = max(target, compact[0])
            if m.resident_average > target:
                resize(m, target)
        # A previous long document can leave fragmented cached slabs.
        # Avoid the larger prefill tiles on the first downward transition.
        dropping_large_kv = (
            self.mid_chunk
            and 98304 < n + limit <= 131072
            and any(i.limit > 131072 for i in m.indices.values())
        )
        reserve(m, n + limit)
        # When a long request evicts the draft, keep target reuse available.
        if n + limit <= self.spec_limit and not cached:
            self.enable_draft()
        spec = self.spec
        if spec:
            spec.draft.index.peer_kv = bool(self.decode_slots)
            spec.draft.index.reserve(n + limit, max(0, cached - 1))
            if cached:
                boundaries = {p: h for p, h in prev.boundaries.items() if p in saved}
        if dropping_large_kv and not cached:
            sync()
            torch.cuda.empty_cache()
        if self.auto_slots and target > m.resident_average:
            # A shortened, edited request may still refer to the larger KV
            # arrays. Do not claim their backing storage for a second use.
            live = max(
                [i.limit for i in m.indices.values()]
                + ([spec.draft.index.limit] if spec else [])
            )
            if live <= 32768 or (self.extended_slots and target <= 304):
                torch.cuda.empty_cache()
                try:
                    ahead_rows = n - 1 - cached
                    deferred = (
                        self.defer_growth
                        and self.residency
                        and self.ahead_min <= ahead_rows < 2 * self.chunk - 1
                        and n + limit <= self.ahead_limit
                        and self.chunk >= self.ahead_min
                    )
                    resize(m, target, m.pending_growth if deferred else None)
                except torch.cuda.OutOfMemoryError:
                    m.pending_growth.clear()
                    # Allocation precedes publication of the new slot table.
                    resize(m, m.base_slots)
                    torch.cuda.empty_cache()
        if exact:
            if spec:
                spec.mirror.update(cut, cached)
                spec.verifier.hidden[0].copy_(boundaries[n])
                spec.verifier.logits[0].copy_(prev.logits)
                sync()
            if self.residency:
                self.residency.init_scores(m.prior, exact=True)
            if jumbo and self.decode_slots:
                self.grow_decode_cache()
            self.prefix = prev
            return prev.first, n
        del prev
        cuts = {}
        if reuse:
            cuts, saved = checkpoints(n, cached, saved, bool(self.decode_slots))
        new = tokens[cached:-1]
        if spec and cached:
            spec.draft.seed([tokens[cached]], boundaries[cached][None], cached - 1)
            boundaries = {p: h for p, h in boundaries.items() if p in saved}
        # A few new rows still require the batch arithmetic and sparse
        # attention reduction used when the whole input was processed.
        if new:
            # One bounded DMA target per rank for every layer and every chunk.
            # It stays live until the last native restore has drained both GPUs.
            use_wave = self.wave_order is not None and len(new) >= 2 * self.chunk - 1
            ahead = (
                not use_wave
                and self.residency
                and n + limit <= self.ahead_limit
                and len(new) >= self.ahead_min
            )
            if ahead:
                m.ahead_fraction = self.prefetch_fraction
            else:
                for d in (0, 1):
                    count = E - min(pair[d].capacity for pair in m.banks.values())
                    if tiny:
                        count = min(count, len(new) * K)
                    scratch = torch.empty(
                        (count, 2, PER_MATRIX), device=d, dtype=torch.uint8
                    )
                    for pair in m.banks.values():
                        pair[d].prefill_scratch = scratch
                del scratch
            if self.batch_maps and not use_wave and not tiny:
                from batch.slots import prepare

                prepare(m, self.prefetch_fraction if ahead else None)

            def emit(start, h):
                end = start + len(h)
                spec.draft.seed(tokens[start + 1 : end + 1], h, start)
                for pos in cuts:
                    if start < pos <= end:
                        boundaries[pos] = h[pos - start - 1].clone()

            if use_wave:
                from batch.waves import wave

                size = self.wave_chunk if len(new) >= 24575 else self.chunk
                # This band has both a released draft bank and a bounded KV
                # allocation. A suffix after editing a longer request may
                # retain a larger KV arena and must use the regular chunk.
                if (
                    self.mid_chunk
                    and not dropping_large_kv
                    and spec
                    and 98304 < n + limit <= 131072
                    and len(new) >= 24575
                    and max(i.limit for i in m.indices.values()) <= 131072
                    and spec.draft.index.limit <= 131072
                ):
                    size = self.mid_chunk
                wave(m, new, size, cuts, emit if spec else None, self.wave_order)
            else:
                for j in range(0, len(new), self.chunk):
                    start = m.pos
                    batch = new[j : j + self.chunk]
                    m.promote = bool(
                        self.residency
                        and self.residency.tail_weight
                        and j + len(batch) == len(new)
                    )
                    groupname = (
                        "ahead" if ahead and len(batch) >= self.ahead_min else "divide"
                    )
                    if (
                        self.batch_maps
                        and len(batch) <= 16
                        and not m.promote
                        and not ahead
                    ):
                        # Keep a very short extension entirely on the GPU.
                        groupname = "tail" if tiny else "small"
                    h = prefill(
                        m,
                        batch,
                        snapshots=cuts,
                        return_hidden=bool(spec),
                        groupname=groupname,
                    )
                    if spec:
                        emit(start, h)
                        del h
        if m.pending_growth:
            raise RuntimeError("unfilled expert pages before decode")
        first = m.step(tokens[-1])
        if self.auto_slots and restore_slots and m.resident_average < restore_slots:
            # Release temporary prefilling space before rebuilding the hot tier.
            for pair in m.banks.values():
                for b in pair:
                    b.prefill_scratch = None
            sync()
            torch.cuda.empty_cache()
            resize(m, restore_slots)
        if self.residency:
            self.residency.init_scores(
                m.prior, weight=min(16, 8192 / max(1, n - cached))
            )
        if spec:
            for pair in m.banks.values():
                for b in pair:
                    b.prefill_scratch = None
            spec.draft.reload_experts()
            spec.draft.boot()
            spec.mirror.update(cut, cached)
        if jumbo and self.decode_slots:
            self.grow_decode_cache()
        if reuse:
            saved.update(cuts)
            saved[n] = self.snapshot()
            if spec:
                boundaries[n] = spec.verifier.hidden[0].to(0)
            logits = m.logits.clone() if spec else None
            sync()
            self.prefix = Prefix(tokens, saved, first, boundaries, logits)
        return first, cached
