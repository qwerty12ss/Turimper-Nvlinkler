"""NemoChonk 95B-A7B MXFP4 text backend for Turimper Nvlinkler."""

import ctypes as C
import json
import os
import time
from pathlib import Path

import torch

from schema import check_index

STATE = Path(os.getenv("TURIMPER_STATE", Path.home() / ".local/state/nemo75"))
NAME = "NemoChonk-Nano-95B-A7B-Preview"
DEFAULT = Path.home() / ".local/share/ai-models" / NAME
SHAPE = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
D, L, H, E, K = 3072, 768, 2048, 512, 10
CONTEXT = 2048
SPLIT = 36
PER_MATRIX = H * L // 2
FP = torch.float32
I32 = torch.int32
U8 = torch.uint8


def validate(root):
    cfg = json.loads((root / "params.json").read_text())
    # These are dimensions in the compiled kernels, not tuning defaults.
    shapes = [
        (
            cfg,
            {
                "dim": D,
                "n_heads": 16,
                "n_kv_heads": 1,
                "head_dim": 256,
                "vocab_size": 262144,
                "n_layers": 72,
                "hybrid_layer_pattern": SHAPE,
                "hidden_dim": 12288,
                "ffn_type": "squared_relu",
                "squared_relu_tanh_clamp_scale": 16.0,
                "nope": "nope",
                "norm_eps": 1e-5,
                "ssmax_scaling": False,
                "tied_embeddings": False,
            },
        ),
        (
            cfg["moe"],
            {
                "num_experts": E,
                "num_experts_per_tok": K,
                "expert_latent_dim": L,
                "expert_hidden_dim": H * 2,
                "routed_scale": 3.16,
                "router_bias_space": "score",
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "num_expert_groups": 1,
                "num_shared_experts": 1,
                "expert_latent_rms_norm": True,
                "use_load_balancing_bias": True,
            },
        ),
        (
            cfg["gdp"],
            {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 3,
                "output_gate": "mamba2",
            },
        ),
        (cfg["gdp"]["decay"], {"activation": "softplus", "lower_bound": None}),
        (cfg["dsa"], {"topk": CONTEXT, "ssmax_scaling": False, "match_nope": True}),
        (
            cfg["residual"]["wide_residual"],
            {"num_residuals": 3, "wide_embedding": False},
        ),
        (cfg["residual"]["wide_residual"]["retention"], {"max_forget": 0.1}),
        (cfg["converted"], {"PackMxfp4RoutedExperts": True}),
    ]
    for section, required in shapes:
        for key, value in required.items():
            if section.get(key) != value:
                raise ValueError(
                    f"Unsupported Nano checkpoint field {key}: {section.get(key)}"
                )
    return cfg


def devices():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose just the NVLink pair via CUDA_VISIBLE_DEVICES")
    for d in (0, 1):
        if torch.cuda.get_device_capability(d) != (
            7,
            5,
        ) or not torch.cuda.can_device_access_peer(d, 1 - d):
            raise RuntimeError("Need two SM75 cards with bidirectional P2P")


def native(path=None):
    dll = C.CDLL(str(path or STATE / "libnemo75.so"))
    for op in (
        "init",
        "step",
        "capture",
        "reset",
        "restore",
        "push",
        "set_index",
        "set_peer",
        "set_striped",
        "set_policy",
        "schedule",
        "expert_panels",
        "release_verify",
        "setup_verify",
        "verify",
        "verify_at",
        "commit_accepted",
        "read_hidden",
        "read_current",
        "test_expert",
        "time_expert",
        "time_dense",
    ):
        f = getattr(dll, op)
        f.restype = C.c_char_p

        def call(*args, f=f):
            err = f(
                *[
                    C.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a
                    for a in args
                ]
            )
            if err:
                raise RuntimeError(err.decode())

        setattr(dll, op, call)
    return dll


def pointers(items):
    return (C.c_void_p * len(items))(
        *(
            t.data_ptr()
            + int(getattr(t, "paged_e8m0", False) or getattr(t, "indirect", False))
            if t is not None
            else 0
            for t in items
        )
    )


def sync():
    for d in (0, 1):
        torch.cuda.synchronize(d)


class Bank:
    """A TP half. Static addresses permit refreshing the hot set between requests."""

    def __init__(self, rank, capacity, paged=False, host=None):
        self.rank, self.capacity = rank, capacity
        self.host = (
            host
            if host is not None
            else torch.empty((E, 2, PER_MATRIX), dtype=U8, pin_memory=True)
        )
        self.hot = torch.empty((capacity, 2, PER_MATRIX), dtype=U8, device=rank)
        self.scales = (
            None
            if paged
            else torch.empty((E, 2, PER_MATRIX // 16), dtype=U8, device=rank)
        )
        self.slot = torch.full((E,), -1, device=rank, dtype=I32)

    @property
    def payload(self):
        return getattr(self, "addresses", self.hot)

    def at(self, index):
        if index < len(self.hot):
            return self.hot[index]
        for base, extra in self.extents.values():
            if base <= index < base + len(extra):
                return extra[index - base]
        raise IndexError("expert slot outside bank")

    def args(self):
        return [self.host, self.payload, self.scales, self.slot]

    def place(self, order):
        ids = order[: self.capacity].long().cpu()
        if len(ids.unique()) != self.capacity or ids.min() < 0 or ids.max() >= E:
            raise ValueError("bad placement")
        table = torch.full((E,), -1, dtype=I32)
        table[ids] = torch.arange(len(ids), dtype=I32)
        # Keep the host bank immutable. A new table is published only after the copies.
        # Issue H2D directly from the pinned bank. CPU index_select would
        # first create a pageable copy of every resident expert.
        for slot, e in enumerate(ids.tolist()):
            self.at(slot).copy_(self.host[e], non_blocking=True)
        self.slot.copy_(table)


class Engine:
    def __init__(
        self,
        root=DEFAULT,
        slots=368,
        graph=True,
        overlap=True,
        profile=None,
        extended=False,
        accelerated=False,
        striped=False,
        paged=False,
        elastic=False,
        host_node=None,
        compact=0,
        mtp_depth=2,
    ):
        start = time.monotonic()
        devices()
        if type(mtp_depth) is not int or not 1 <= mtp_depth <= 5:
            raise ValueError("MTP capacity must be 1..5")
        self.mtp_depth = mtp_depth
        self.root = Path(root)
        validate(self.root)
        if not 1 <= slots <= 512:
            raise ValueError("Invalid hot expert count")
        for d in (0, 1):
            free, _ = torch.cuda.mem_get_info(d)
            need = slots * 28 * 2 * PER_MATRIX + int(5.85 * 2**30)
            if free < need:
                raise RuntimeError(
                    f"GPU {d}: {free / 2**30:.2f} GiB free, need {need / 2**30:.2f}"
                )
        if (
            int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            < 68 * 1024**2
        ):
            raise RuntimeError("Need 68 GiB available RAM for the full pinned bank")
        if compact and (not accelerated or not striped or compact & ~31):
            raise ValueError("compact matrices require striped TP2")
        self.compact = compact
        self.elastic = elastic
        self.resident_average = self.base_slots = slots
        self.prior = profile
        self.residency = None
        if accelerated:
            if not extended or profile is None:
                raise ValueError("TP2 decode requires DSA and a placement prior")
            from decode.layout import capacities

            layout = capacities(profile, slots, tilt=2.0)
            self.remote = {}
            self.dense_workspace = [
                torch.empty(18528 * D, dtype=torch.half, device=d) for d in (0, 1)
            ]
        self.lib = native()
        if compact:
            from decode.compact import pack

            if self.lib.compact_flags(compact):
                raise RuntimeError("invalid compact mask")
        self.refs = []
        self.banks = {}
        self.hist = {}
        self.state = []
        self.graph, self.overlap = graph, overlap
        from safetensors import safe_open

        index = check_index(self.root, SHAPE)
        files = {
            f: safe_open(str(self.root / f), framework="pt", device="cpu")
            for f in set(index.values())
        }

        def get(name):
            return files[index[name]].get_tensor(name)

        self.emb = get("tok_embeddings.weight").half().pin_memory()
        self.head = [
            w.to(d, dtype=torch.half)
            for d, w in enumerate(get("output.weight").chunk(2))
        ]
        if compact & 16:
            self.head = [pack(t) for t in self.head]
        self.final = get("wide_residual_readout.read_logit").float().sigmoid().to(1)
        self.norm = get("norm.weight").float().to(1)
        self.token = torch.zeros(1, device=0, dtype=I32)
        self.logits = torch.empty(262144, device=1)
        self.lib.init(
            self.emb, *self.head, self.final, self.norm, self.token, self.logits
        )
        layers = {}
        for i in range(len(SHAPE)):
            if SHAPE[i] == "E":
                continue
            d = int(i >= SPLIT)

            def w(s, i=i):
                return get(f"layers.{i}." + s)

            def weights(prefix, names, d=d):
                return torch.cat([w(prefix + n + ".weight") for n in names]).to(
                    d, dtype=torch.half
                )

            def wide(p, d=d):
                return torch.cat(
                    [
                        w(p + "_connection.reader.read_logit").float().sigmoid(),
                        2 * w(p + "_connection.writer.write_logit").float().sigmoid(),
                        1
                        - 0.1
                        * (
                            -w(
                                p + "_connection.writer.discount.retention_logit"
                            ).float()
                        ).sigmoid(),
                    ]
                ).to(d)

            def f(s, d=d):
                return w(s).to(d, dtype=FP)

            def h(s, d=d):
                return w(s + ".weight").to(d, dtype=torch.half)

            def cache(n, d=d):
                t = torch.zeros(n, device=d)
                self.state.append(t)
                return t

            ar = an = fr = fn = sr = sn = qkv = o = conv = decay = on = w1 = w2 = (
                router
            ) = down = up = bias = ln = c = r = hist = None
            if SHAPE[i] in "M*":
                ar, an = wide("attention"), f("attention_norm.weight")
                names = ["wq", "wk", "wv"]
                if SHAPE[i] == "M":
                    names += ["wo_gate", "w_decay", "w_beta"]
                    conv = (
                        torch.cat(
                            [w("attention." + k + "_conv1d.weight") for k in "qkv"]
                        )
                        .float()
                        .to(d)
                    )
                    decay = torch.cat(
                        [
                            w("attention.decay.A_log").float().exp(),
                            w("attention.decay.dt_bias").float(),
                        ]
                    ).to(d)
                    on = f("attention.o_norm.weight")
                    c, r = cache(16896 * 3), cache(24 * 64 * 128)
                else:
                    c = None if extended else cache(CONTEXT * 512)
                qkv = weights("attention.", names)
                o = h("attention.wo")
            moe = SHAPE[i + 1 : i + 2] == "E"
            if moe or SHAPE[i] == "-":
                fr, fn = wide("ffn"), f("ffn_norm.weight")
                prefix = "shared_experts." if moe else "ffn.ffn."
                w1, w2 = h(prefix + "w1"), h(prefix + "w2")
            if moe:
                sr = f("shortcut_moe_reader.read_logit").sigmoid()
                sn = f("shortcut_moe_pre_norm.weight")
                router = h("gate")
                down, up = h("routed_expert_down_proj"), h("routed_expert_up_proj")
                bias, ln = f("router_biases"), f("routed_expert_norm.weight")
                self.hist[i] = hist = torch.zeros(E, device=d, dtype=I32)
            if accelerated:

                def split(t, bit, kind=0):
                    if t is None:
                        return
                    if striped and kind:
                        n = t.numel() // D
                        packed = (
                            t.view(n // 16, 2, 8, D)
                            if kind == 11
                            else t.view(D, n // 16, 2, 8)
                        )
                        a, b = packed.unbind(1 if kind == 11 else 2)
                        shape = (t.shape[0] // 2, t.shape[1])
                        lower = a.contiguous().view(shape)
                        lower.upper = b.contiguous().view(shape).to(1 - d)
                        lower.stripe = kind
                    else:
                        a, b = t.chunk(2)
                        lower = a.clone()
                        lower.upper = b.to(1 - d)
                    if compact & bit:
                        packed = pack(lower)
                        packed.upper = pack(lower.upper)
                        packed.stripe = getattr(lower, "stripe", 0)
                        lower = packed
                    lower.workspace = self.dense_workspace[d]
                    return lower

                qkv, o, w1, w2 = (
                    split(qkv, 1),
                    split(o, 2),
                    split(w1, 4, 11),
                    split(w2, 8, 12),
                )
                self.remote[len(layers)] = [
                    getattr(t, "upper", None) for t in (qkv, o, w1, w2)
                ]
            layers[i] = [
                ar,
                an,
                fr,
                fn,
                sr,
                sn,
                qkv,
                o,
                conv,
                decay,
                on,
                w1,
                w2,
                router,
                down,
                up,
                bias,
                ln,
                c,
                r,
                hist,
            ]
        sync()
        torch.cuda.empty_cache()
        print("dense loaded", time.monotonic() - start, flush=True)
        # The four input shards store expert IDs in lexicographic order.
        local = None
        if host_node is not None:
            from decode.host import pin_bank

            local = pin_bank(len(self.hist), E, PER_MATRIX, host_node)
        for bank_id, i in enumerate(sorted(self.hist, key=str)):
            cap = layout[i] if accelerated else slots
            banks = self.banks[i] = [
                Bank(d, cap, paged, None if local is None else local[bank_id, d])
                for d in (0, 1)
            ]
            for b in banks:
                b.allocation_min = min(layout.values()) if accelerated else cap
                if elastic:
                    from decode.elastic import table

                    table(b)
            scales = torch.empty((2, E, 2, PER_MATRIX // 16), dtype=U8)
            for e in sorted(range(E), key=str):
                prefix = f"layers.{i}.experts.{e}."
                for j in (0, 1):
                    for tag in ("weight", "weight_scale"):
                        a = get(f"{prefix}w{j + 1}.{tag}")
                        for d, chunk in enumerate(a.chunk(2, dim=j)):
                            dst = (
                                banks[d].host[e, j]
                                if tag == "weight"
                                else scales[d, e, j]
                            )
                            dst.view_as(chunk).copy_(chunk)
            for d, bank in enumerate(banks):
                if paged:
                    from decode.exponents import to_device

                    bank.scales = to_device(scales[d], d)
                else:
                    bank.scales.copy_(scales[d])
            print(
                f"bank {i} ({len(self.banks)}/28) {time.monotonic() - start:.1f}s",
                flush=True,
            )
        if extended:
            from batch.index import attach

            attach(self)
        for ordinal, (i, args) in enumerate(layers.items()):
            self.refs.extend(args)
            args += (
                [t for b in self.banks[i] for t in b.args()]
                if i in self.banks
                else [None] * 8
            )
            buf = pointers(args)
            self.lib.push(int(i >= SPLIT), buf, C.c_size_t(C.sizeof(buf)))
            if accelerated:
                self.lib.set_peer(ordinal, pointers(self.remote[ordinal]))
            if extended and i in self.indices:
                ip = pointers(self.indices[i].args())
                self.lib.set_index(ordinal, ip, C.c_size_t(C.sizeof(ip)))
        self.place(profile)
        if accelerated:
            from decode.resident import Residency

            self.residency = Residency(self, profile, width=mtp_depth + 1)
            self.lib.set_striped(int(striped))
        self.reset()
        self.step(1, True, graph=False)
        if not torch.isfinite(self.logits).all():
            raise RuntimeError("non-finite logits")
        if graph:
            self.lib.capture(int(overlap))
        self.clear_hist()
        self.reset()
        print(
            "ready",
            {
                "load_seconds": round(time.monotonic() - start, 2),
                "free_MiB": [torch.cuda.mem_get_info(i)[0] // 2**20 for i in (0, 1)],
            },
            flush=True,
        )

    def place(self, profile=None):
        for i, banks in self.banks.items():
            order = (
                torch.arange(E)
                if profile is None
                else torch.argsort(
                    torch.tensor(profile[str(i)]), descending=True, stable=True
                )
            )
            for b in banks:
                b.place(order)
        sync()

    def clear_hist(self):
        for t in self.hist.values():
            t.zero_()
        sync()

    def profile(self):
        return {str(k): v.tolist() for k, v in self.hist.items()}

    def hit_rate(self):
        hits = count = 0
        for i, banks in self.banks.items():
            h = self.hist[i].cpu()
            hits += h[banks[0].slot.cpu() >= 0].sum().item()
            count += h.sum().item()
        return hits / max(1, count)

    def reset(self):
        for t in self.state:
            t.zero_()
        self.lib.reset()
        self.pos = 0

    def step(self, token, output=True, graph=None):
        limit = self.indices[5].limit if hasattr(self, "indices") else CONTEXT
        if self.pos >= limit or not 0 <= token < 262144:
            raise ValueError("position or token outside backend bounds")
        self.token.fill_(token)
        torch.cuda.current_stream(0).synchronize()
        self.lib.step(
            2 if output and self.pos >= 8192 else int(output),
            int(self.graph if graph is None else graph),
            int(self.overlap),
        )
        self.pos += 1
        if output:
            return int(self.logits.argmax().item())
