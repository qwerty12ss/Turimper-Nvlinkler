"""H13. One model, one in-flight request per TP rank, immutable H12 weights.

begin(pool, borrow, mode, verify=False, mark=None) replaces the three lines
restore(weights=False), borrow.enter(), hot.enter(). end and seed replace
hot.end and pool.seed. Leave hcfast.layout and borrow.end_chunk in place.
Mode 0 uses the original code. If bypassing this module for mode 0, invalidate
the previous snapshot before that request with invalidate(pool).

No new decode kernels, graph changes, LRU policy or weight transformations.
The diagnostics .so is used ONLY with verify=True. Do not time audit runs.
"""
from pathlib import Path
import ctypes as C
import hashlib
import torch

_WEIGHTS = ('w13_weight', 'w2_weight')
_SCALES = ('w13_weight_scale', 'w2_weight_scale')
_STAGE_SHA = '34cbdeb649c576e67613b160e2f72a998bf9318bcea530f9f241bcddbb6e61d2'
_LAYERS = range(40)
_IDS = list(range(256))


def _check(rc):
    if rc:
        raise RuntimeError(f'H13 expert handoff CUDA error {rc}')


def _stream():
    return torch.cuda.current_stream().cuda_stream


def _bytes(t):
    return t.stride(0) * t.element_size()


def invalidate(pool):
    s = getattr(pool, '_resident13', None)
    if s is not None:
        s.valid = False


def _compose(pre, caps, seeds, offsets):
    """Match H12 decode layout for all 256 scale rows, even unused rows."""
    gather, canonical = [], []
    for l in _LAYERS:
        n, off = caps[l], offsets[l]
        if (sorted(pre[l]) != _IDS or len(seeds[l]) != n or
                len(set(seeds[l])) != n or not 0 <= off <= 256-n):
            raise ValueError(f'H13 invalid layout at layer {l}')
        inverse = [0]*256
        for i, e in enumerate(pre[l]):
            inverse[e] = i
        post = _IDS.copy()
        post[off:off+n] = seeds[l]
        gather.append([inverse[e] for e in post])
        canonical.append(post)
    return gather, canonical


def _plan(meta, caps, hot, target):
    """Read both directions of the *actual* LRU, not the initial seeds.

    Return None on an incomplete or inconsistent table. This is pure CPU
    planning: keep all old weights intact until every layer passed validation.
    """
    import warm
    src = []
    off = 0
    for l, n in enumerate(caps):
        tab = meta[l]
        live = tab[256:256+n]
        if len(live) != n:
            return None
        lut = [-1]*256
        pos = {}
        for i, e in enumerate(live):
            if not 0 <= e < 256 or lut[e] != -1:
                return None
            lut[e] = i
            pos[e] = off + i
        if tab[:256] != lut or not pos.keys() <= hot[l]:
            return None
        src.append(pos)
        off += n
    # Copy retained layer-0 rows out of harm's way first. For the other
    # layers a permutation is sufficient, plus host copies into the holes.
    npath, chains = warm.paths(target, src)
    words = []
    for e, slot in src[0].items():
        words.extend((e, slot))
    holes = []
    for l in _LAYERS:
        start = len(words)
        for i, e in enumerate(_IDS if l == 0 else target['seed'][l]):
            if e not in src[l]:
                words.extend((i, e))
        if start != len(words):
            holes.append((l, start, (len(words)-start)//2))
    if sum(count for _, _, count in holes) != 256:
        raise RuntimeError('H13 hole count mismatch')
    # All int2 maps come before the arbitrary-length compact() plan so their
    # device pointers are always 8-byte aligned. Upload once per request.
    at = len(words)
    words.extend(chains)
    return words, holes, npath, at


def _identity(p, b):
    # pre_register() stores raw C pointers and unconditionally repopulates
    # both planes. Skip it only after a successful cold enter with those pointers.
    h = p.hot
    return (id(h), id(b), h.lib._handle, p.lib._handle, p.meta.data_ptr(),
            tuple(t.data_ptr() for t in (*p.pool, *b.views, h.order, h.inv,
                                          h.backup, h.work, h.counts)),
            tuple((l, h.cap[l], *(t.data_ptr() for t in ts),
                   *(p.banks[l][k].data_ptr() for k in _WEIGHTS))
                  for l, ts in h.gemm.items()))


class _State:
    def __init__(self, p, b):
        self.valid = False
        self.supported = False
        self.mode = 0
        self.audit = None
        h = p.hot
        if (p.transfer is None or h.adaptive or p.stage or p.helper or
                h.full != 0 or b.index != 0 or h.cap[0] != 256 or
                sum(h.cap) != p.slots + 256 or
                p.meta.shape != (40, 8192) or p.meta.dtype != torch.uint8 or
                not p.meta.is_contiguous() or
                hashlib.sha256(Path(p.lib._name).read_bytes()).hexdigest() != _STAGE_SHA):
            return
        self.identity = _identity(p, b)
        self.caps = list(p.layout['cap'])
        pre = h.order.cpu().tolist()
        if pre[0] != _IDS or min(self.caps) <= 0 or sum(self.caps) != p.slots:
            return
        self.hot = [set(row[:n]) for row, n in zip(pre, h.cap)]
        if any(not set(row) <= self.hot[l] for l, row in enumerate(p.layout['seed'])):
            return
        self.target = dict(cap=[0]+list(h.cap[1:]),
                           seed=[[]]+[pre[l][:h.cap[l]] for l in range(1, 40)])
        gather, self.post = _compose(pre, self.caps, p.layout['seed'], p.offset)
        self.gather = torch.tensor(gather, device=p.meta.device, dtype=torch.int32)
        self.supported = True


def _gather(p, l, indices):
    for key in _SCALES:
        orig = p.banks[l][key]
        tmp = p.plane_tmp[:orig.nbytes].view(orig.dtype).view(orig.shape)
        torch.index_select(orig, 0, indices, out=tmp)
        orig.copy_(tmp)


def _compact(p, ptr, paths, stream):
    for w in p.pool:
        _check(p.lib.compact(w.data_ptr(), ptr, paths, _bytes(w), stream))


def _transfer(p, dst, src, ptr, count, stream):
    for to, origin in zip(dst, src):
        if _bytes(origin) != _bytes(to):
            raise RuntimeError('H13 incompatible FP8 planes')
        _check(p.transfer.lib.transfer(to.data_ptr(), origin.data_ptr(),
                                        _bytes(to), ptr, count, stream))


def _retain(p, b, s, plan, mark):
    words, holes, npath, at = plan
    buf = torch.tensor(words, device=p.meta.device, dtype=torch.int32)
    ptr = buf.data_ptr()
    stream = _stream()
    _transfer(p, b.views, p.decode[0], ptr, s.caps[0], stream)
    mark('r13_layer0')
    _compact(p, ptr + at*4, npath, stream)
    mark('r13_compact')
    h = p.hot
    for l, offset, n in holes:
        dst = h.gemm[l] if l else b.views
        _transfer(p, dst, (p.banks[l][k] for k in _WEIGHTS),
                  ptr + offset*4, n, stream)
    mark('r13_fill')
    # Same borrow bookkeeping as Borrow.enter; head is restored by end_chunk
    # or by k7_routes.finish if this request is cancelled during prefill.
    p.prefill[b.index] = b.views
    b.extra = dict(index=0, gate=0)
    b.stream = stream
    b.slice, b.back = b.head.view(-1), b.pin.view(-1)
    b.active = True
    for l in h.gemm:
        _gather(p, l, h.order[l])
    h.split = False
    h.live = True
    print('H13 resident', p.rank, 'kept', p.slots, 'host_rows', 256,
          'chains', npath, 'plan_bytes', buf.nbytes, flush=True)


def _verify_lru(p, stage):
    p.errors.zero_()
    _check(p.lib.verify_tables(p.errors.data_ptr(), _stream()))
    errors = p.errors.cpu().tolist()
    if any(errors):
        raise RuntimeError(('H13 LRU bit mismatch', p.rank, stage, errors))
    print('H13 LRU verified', stage, p.rank, p.slots, errors, flush=True)


def _verify(p, s, decoding):
    # Verify both weight projections against the canonical pinned banks and
    # ALL scale rows (including inactive positions) against the pinned backup.
    if s.audit is None:
        lib = C.CDLL(str(Path(__file__).with_name('libresident13.so')))
        ptr, i = C.c_void_p, C.c_int
        lib.audit13.argtypes = [ptr, ptr, i, ptr, i, ptr, ptr]
        lib.audit13.restype = i
        s.audit = lib.audit13
        s.post_gpu = torch.tensor(s.post, device=p.meta.device, dtype=torch.int32)
    errors = torch.zeros((40, 4), dtype=torch.int32, device=p.meta.device)
    stream = _stream()
    total = 0
    for l in _LAYERS:
        bank = p.banks[l]
        dst = p.decode[l] if decoding else (p.hot.gemm[l] if l else p.prefill[l])
        for j, k in enumerate(_WEIGHTS + _SCALES):
            if j < 2:
                src, to = bank[k], dst[j]
                ids = p.order[l] if decoding else p.hot.order[l]
                n = s.caps[l] if decoding else p.hot.cap[l]
            else:
                src, to = p.scales[l,k], bank[k]
                ids = s.post_gpu[l] if decoding else p.hot.order[l]
                n = 256
            if _bytes(src) != _bytes(to) or len(to) < n:
                raise RuntimeError('H13 audit shape mismatch')
            _check(s.audit(src.data_ptr(), to.data_ptr(), _bytes(to), ids.data_ptr(),
                           n, errors.data_ptr()+4*(l*4+j), stream))
            total += _bytes(to)*n
    err = errors.cpu().tolist()
    bad = [(l, row) for l, row in enumerate(err) if any(row)]
    if bad:
        raise RuntimeError(('H13 mismatched 16-byte groups', p.rank, decoding, bad))
    if decoding:
        # Inverse lookup must refer to the same seed IDs as the actual planes.
        meta = p.meta.view(torch.int32)[:, :512].cpu().tolist()
        for l, n in enumerate(s.caps):
            row = p.layout['seed'][l]
            expected = [-1]*256
            for i, e in enumerate(row):
                expected[e] = i
            if meta[l][:256+n] != expected + list(row):
                raise RuntimeError(('H13 bad seed metadata', p.rank, l))
    print('H13 bitwise audit', p.rank, 'decode' if decoding else 'prefill',
          'bytes', total, 'errors', 0, flush=True)


def begin(pool, borrow, mode, verify=False, mark=None):
    """Return whether the request reused live rows. Cold path is always legal."""
    p, b = pool, borrow
    mark = mark or (lambda name: None)
    if p.ready or p.hot.live or b.active or b.calls:
        raise RuntimeError('H13 overlapping requests')
    s = getattr(p, '_resident13', None)
    if s is None or (s.supported and s.identity != _identity(p, b)):
        s = p._resident13 = _State(p, b)
    ready, s.valid = s.valid, False   # interrupted prefill cannot be reused
    s.mode = int(mode) if s.supported else 0
    s.verify = bool(verify)
    if s.verify and not s.supported:
        raise RuntimeError('H13 cannot verify this pool configuration')
    plan = None
    if ready and s.mode >= 1:
        meta = p.meta.view(torch.int32)[:, :512].cpu().tolist()
        plan = _plan(meta, s.caps, s.hot, s.target)
        if plan is None:
            print('H13 invalid or incomplete LRU, cold restore', p.rank, flush=True)
        elif s.verify:
            _verify_lru(p, 'previous')
    mark('r13_snapshot')
    p.restore(weights=False)
    mark('r13_restore')
    if plan is not None:
        _retain(p, b, s, plan, mark)
    else:
        b.enter()
        p.hot.enter()
        print('H13 cold', p.rank, 'mode', s.mode, 'requested', mode, flush=True)
    mark('r13_enter')
    if s.verify:
        _verify(p, s, False)
    return plan is not None


def end(pool):
    s = pool._resident13
    if s.mode < 2:
        pool.hot.end()
        return
    h = pool.hot
    if any(v != h.chunks for l, v in enumerate(h.calls) if l != h.full):
        raise RuntimeError('H13 incomplete prefill')
    h.live = False
    # Current scales are still in hot-prefill order. reset_tables changes
    # metadata only. The composed gather is deferred until seed().
    _check(pool.lib.reset_tables(_stream()))


def seed(pool):
    p = pool
    s = p._resident13
    if s.mode < 2:
        p.seed()
    else:
        if p.ready or p.hot.live:
            raise RuntimeError('H13 invalid seed state')
        p.stamp[0].record()
        stream = _stream()
        _compact(p, p.plan.data_ptr(), p.npath, stream)
        p.transfer.fill(p)
        for l, order in p.order.items():
            _gather(p, l, s.gather[l])
            _check(p.lib.set_seed(l, order.data_ptr(), stream))
        p.stamp[1].record()
        p.ready = True
        print('Primed expert cache', p.rank, p.slots, 'H13 composed scales', flush=True)
    if s.verify:
        _verify(p, s, True)
    s.valid = s.supported
