"""Per-layer causal DSA cache. Stable device table entries for CUDA Graph."""

import torch
from batch.stable import product
from torch.nn.functional import layer_norm
from batch.group import call, library
from engine import SHAPE, SPLIT, FP, D

HP = torch.float16
MAXIMUM = 524288
KEEP = 2048


class Index:
    peer_kv = False

    def __init__(self, get, i):
        self.rank = d = int(i >= SPLIT)

        def load(tag, shape, dtype=FP):
            name = f"layers.{i}.attention.indexer.{tag}"
            t = get(name)
            if t.dtype != torch.bfloat16 or tuple(t.shape) != shape:
                raise ValueError(f"{name} has unexpected tensor type/shape")
            return t.to(d, dtype=dtype)

        self.qn = [load("q_input_norm." + f, (D,)) for f in ("weight", "bias")]
        self.kn = [load("k_norm." + f, (128,)) for f in ("weight", "bias")]
        self.wq = load("wq_b.weight", (512, D), HP)
        self.wk = torch.cat(
            [load("wk.weight", (128, D), HP), load("weights_proj.weight", (4, D), HP)]
        )
        self.table = torch.empty(2, device=d, dtype=torch.int64)
        self.limit = 0
        self.reserve(KEEP, 0)

    def args(self):
        return [self.table, self.wq, self.wk, *self.qn, *self.kn]

    def reserve(self, length, valid):
        if not 0 <= valid <= length <= MAXIMUM:
            raise ValueError("invalid cursor")
        cap = max(KEEP, ((length + 16383) // 16384) * 16384) if length > KEEP else KEEP
        # A fresh request in the middle band can trade these slabs for
        # 8192-row prefill waves. Keep any referenced prefix in place.
        downsize = (self.limit > 131072 and cap <= 131072) or (
            self.limit > 262144 and cap <= 262144
        )
        if cap <= self.limit and (valid or (not downsize and cap * 4 >= self.limit)):
            return
        if not valid:
            self.kv = self.keys = None
            self.limit = 0
        # Only the private draft cache may move. Its table, query and
        # index keys remain local, as do all target caches.
        owner = 1 - self.rank if self.peer_kv and cap > 262144 else self.rank
        kv = torch.empty((cap, 512), dtype=HP, device=owner)
        keys = torch.empty((cap, 128), dtype=HP, device=self.rank)
        if valid:
            kv[:valid].copy_(self.kv[:valid])
            keys[:valid].copy_(self.keys[:valid])
        self.kv, self.keys = kv, keys
        self.table.copy_(
            torch.tensor([kv.data_ptr(), keys.data_ptr()], dtype=torch.int64)
        )
        self.limit = cap

    def forward(self, x, z, pos):
        n = len(x)
        total = pos + n
        assert total <= self.limit
        self.kv[pos:total].copy_(z[:, 4096:])
        kw = product(x, self.wk.T, out_dtype=FP)
        self.keys[pos:total].copy_(layer_norm(kw[:, :128], (128,), *self.kn, eps=1e-6))
        query = z[:, :4096].half().contiguous()
        out = torch.empty_like(query)
        chosen = None
        if total > KEEP:
            chosen = torch.empty((n, KEEP), device=x.device, dtype=torch.int32)
            start = max(0, KEEP - pos)
            q_in = layer_norm(x[start:].float(), (D,), *self.qn, eps=1e-6).half()
            q = product(q_in, self.wq.T).view(-1, 4, 128)
            prob = kw[start:, 128:].contiguous()
            # Fused KQ + ReLU + weighted head reduction, FP32 scores. Limit
            # scratch per stream independently of the visible context length.
            chunk = min(1024, max(64, 2**25 // total // 16 * 16))
            for j in range(0, n - start, chunk):
                qt = q[j : j + chunk]
                first = pos + start + j
                length = first + len(qt)
                stride = (length + 7) // 8 * 8
                scores = torch.empty((len(qt), stride), device=x.device, dtype=FP)
                call(
                    library("score").batch_score,
                    4 if stride >= 24576 else 2,
                    len(qt),
                    first,
                    stride,
                    qt,
                    self.keys,
                    prob[j:],
                    scores,
                )
                call(
                    library("rank").batch_select,
                    len(qt),
                    first,
                    stride,
                    scores,
                    chosen[start + j :],
                )
                del scores
        call(library("mqa").batch_attention, n, pos, 4096, query, self.kv, chosen, out)
        return out


def attach(m):
    from safetensors import safe_open
    import json
    from contextlib import ExitStack

    idx = json.loads((m.root / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with ExitStack() as opened:
        files = {
            f: opened.enter_context(
                safe_open(str(m.root / f), framework="pt", device="cpu")
            )
            for f in set(idx.values())
        }

        def get(name):
            return files[idx[name]].get_tensor(name)

        m.indices = {i: Index(get, i) for i, t in enumerate(SHAPE) if t == "*"}


def reserve(m, length):
    for index in m.indices.values():
        index.reserve(length, m.pos)
