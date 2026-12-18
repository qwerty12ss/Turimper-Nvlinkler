"""MTP layer for greedy speculative decoding. Native target owns all decisions."""

import ctypes as C
from contextlib import contextmanager
import json
from pathlib import Path
import torch
from torch.nn.functional import layer_norm
from engine import pointers, sync, STATE
from batch.index import Index
from batch.prefill import mm
from batch.group import library, call


def rms(z, weight):
    """Use a fixed reduction tree even for a single appended position."""
    if (
        z.ndim != 2
        or z.shape[1] != 3072
        or z.dtype != torch.float32
        or not z.is_contiguous()
    ):
        raise ValueError("invalid MTP seed matrix")
    out = torch.empty_like(z)
    with torch.cuda.device(z.device):
        call(library("fixed_norm").norm_rows, len(z), z, weight, out)
    return out


class Proposer:
    def __init__(self, m, v, draft, mode=1, path=None, guide=False):
        self.m = m
        self.skipped = 0
        self.v = v
        self.draft = draft
        self.lib = C.CDLL(str(path or STATE / "draft.so"))
        self.lib.draft_init.restype = C.c_char_p
        self.lib.propose.restype = C.c_char_p
        self.lib.extend_draft.restype = C.c_char_p
        w = draft.w
        layer = "mtp_layers.0."

        def t(k):
            return w[layer + k + ".weight"]

        self.index = Index(
            lambda s: w[s.replace("layers.5.", layer)].to(torch.bfloat16), 5
        )
        self.qkv = torch.cat([t("attention.w" + p) for p in "qkv"])
        self.result = torch.empty(5, device=0)
        self.args = [
            m.emb,
            *m.head,
            w["mtp_norm_e.weight"],
            w["mtp_norm_h.weight"],
            w["mtp_linear.weight"],
            t("attention_norm"),
            t("ffn_norm"),
            t("shortcut_moe_pre_norm"),
            self.qkv,
            t("attention.wo"),
            t("shared_experts.w1"),
            t("shared_experts.w2"),
            t("gate"),
            t("routed_expert_down_proj"),
            t("routed_expert_up_proj"),
            w[layer + "router_biases"],
            t("routed_expert_norm"),
            w["mtp_norm.weight"],
            *draft.banks[0].args(),
            *draft.banks[1].args(),
            *self.index.args(),
            v.tokens,
            v.hidden,
            v.logits,
            self.result,
        ]
        # GPU 0 keeps the input projection and KV rows for prompt seeding.
        # Verification, including all 262144 logits, uses the target weights.
        self.upper = None
        self.hot_ptr = [
            next(j for j, t in enumerate(self.args) if t is b.hot) for b in draft.banks
        ]
        self.guide = guide
        if guide:
            self.lib.draft_prior.restype = C.c_char_p
            self.lib.begin_history.restype = C.c_char_p
            prior = (C.c_ubyte * 262144)()
            ids = json.loads(
                (
                    Path(__file__).resolve().parents[1] / "results/shortlist.json"
                ).read_text()
            )
            for token in ids:
                if type(token) != int or not 0 <= token < len(prior):
                    raise ValueError("invalid MTP prior")
                prior[token] = 1
            error = self.lib.draft_prior(prior)
            if error:
                raise RuntimeError(error.decode())
        self.configure(mode)

    def start_request(self):
        if self.guide:
            error = self.lib.begin_history()
            if error:
                raise RuntimeError(error.decode())

    def unload_experts(self):
        # The MTP prefill only needs the input projection, K, V and index.
        # Release 768 MiB per device until all target chunks have finished.
        sync()
        for b, j in zip(self.draft.banks, self.hot_ptr):
            b.hot = self.args[j] = None
        torch.cuda.empty_cache()

    def reload_experts(self):
        if self.draft.banks[0].hot is not None:
            return
        torch.cuda.empty_cache()
        for b, j in zip(self.draft.banks, self.hot_ptr):
            b.hot = self.args[j] = b.host.to(b.rank, non_blocking=True)
        self.configure(self.mode)

    def configure(self, mode):
        self.mode = mode
        if getattr(self.m, "compact", 0) & 16:
            if self.lib.draft_packed(1):
                raise RuntimeError("packed MTP projection unavailable")
        if hasattr(self.lib, "draft_parallel"):
            if self.upper is None:
                self.upper = [
                    self.args[i].chunk(2)[1].to(1) for i in (5, 9, 10, 11, 12)
                ]
            self.lib.draft_parallel.restype = C.c_char_p
            error = self.lib.draft_parallel(pointers(self.upper))
            if error:
                raise RuntimeError(error.decode())
        sync()
        ptr = pointers(self.args)
        error = self.lib.draft_init(ptr, C.sizeof(ptr), mode)
        if error:
            raise RuntimeError(error.decode())

    def seed(self, tokens, h, offset=0):
        w = self.draft.w
        em = self.m.emb[torch.tensor(tokens)].to(0).float()
        joined = torch.cat(
            [rms(em, w["mtp_norm_e.weight"]), rms(h, w["mtp_norm_h.weight"])], dim=-1
        )
        x = mm(joined.half(), w["mtp_linear.weight"])
        z = rms(x, w["mtp_layers.0.attention_norm.weight"]).half()
        i = self.index
        end = offset + len(h)
        i.kv[offset:end].copy_(mm(z, self.qkv[4096:]))
        kw = mm(z, i.wk)
        i.keys[offset:end].copy_(layer_norm(kw[:, :128], (128,), *i.kn, eps=1e-6))

    def boot(self):
        self.m.lib.read_hidden(self.v.hidden)
        self.v.logits[0].copy_(self.m.logits)
        sync()

    @contextmanager
    def window(self, limit, budget=1536, sink=64):
        """Shorten the proposal history only, keeping all target KV and all prefix snapshots."""
        end = self.m.pos - 1
        if (
            self.skipped
            or not 0 <= sink < budget < end
            or end + limit >= self.index.limit
        ):
            raise ValueError("invalid private draft history")
        idx = self.index
        original = idx.table.clone()
        skip = end - budget
        views = []
        for src in (idx.kv, idx.keys):
            dst = torch.empty(
                (budget + limit, src.shape[1]), device=idx.rank, dtype=src.dtype
            )
            dst[:sink].copy_(src[:sink])
            dst[sink:budget].copy_(src[sink + skip : end])
            views.append(dst)
        pointers = torch.tensor([view.data_ptr() for view in views], dtype=torch.int64)
        try:
            idx.table.copy_(pointers)
            torch.cuda.synchronize(idx.rank)
            self.skipped = skip
            yield
        finally:
            self.skipped = 0
            torch.cuda.synchronize(idx.rank)
            idx.table.copy_(original)
            torch.cuda.synchronize(idx.rank)

    def suggest(self, token, row, steps):
        if not (
            1 <= steps < self.v.width
            and 0 <= row < self.v.width
            and 0
            < self.m.pos
            <= min(self.m.indices[5].limit, self.index.limit) - steps - 1
        ):
            raise ValueError("invalid MTP window")
        error = self.lib.propose(self.m.pos - 1 - self.skipped, token, row, steps)
        if error:
            raise RuntimeError(error.decode())

    def extend(self, previous):
        if not (
            1 <= previous < self.v.width - 1
            and 0
            < self.m.pos
            <= min(self.m.indices[5].limit, self.index.limit) - previous - 2
        ):
            raise ValueError("invalid MTP continuation")
        error = self.lib.extend_draft(previous)
        if error:
            raise RuntimeError(error.decode())
