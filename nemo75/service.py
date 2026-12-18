"""One local client, one live model. No prompt text is written to the log."""

import argparse
import atexit
import hashlib
import json
import os
import socketserver
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from engine import CONTEXT, DEFAULT, STATE, Engine, sync


def load_profile(local):
    """Use the benchmark's reproducible placement on a fresh install."""
    from engine import SHAPE, E

    path = (
        local if local.exists() else Path(__file__).parent / "results" / "profile.json"
    )
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    layers = {str(i - 1) for i, kind in enumerate(SHAPE) if kind == "E"}
    if (
        not isinstance(data, dict)
        or set(data) != layers
        or any(
            not isinstance(row, list)
            or len(row) != E
            or any(type(n) is not int or not 0 <= n < 2**63 for n in row)
            for row in data.values()
        )
    ):
        raise ValueError(f"Invalid NemoChonk placement profile in {path}")
    return data


class Session:
    def __init__(self, engine):
        self.model = engine
        self.tok = MistralTokenizer.from_file(str(engine.root / "tekken.json"))
        self.prefix = None
        token = self.tok.instruct_tokenizer.tokenizer.get_special_token
        self.start, self.end, self.eos = map(token, ("[THINK]", "[/THINK]", "</s>"))

    def encode(self, text, effort):
        req = ChatCompletionRequest(
            messages=[UserMessage(content=text)], reasoning_effort=effort
        )
        return self.tok.encode_chat_completion(req).tokens

    def ask(self, text, limit=None, effort="low", reuse=False, raw=False):
        start = time.perf_counter()
        if (
            not isinstance(text, str)
            or not text
            or len(text) > max(65536, self.context * 16)
        ):
            raise ValueError("invalid input")
        if effort not in ("low", "high", "max"):
            raise ValueError("unsupported effort")
        key = (text, effort)
        tokens = None
        if reuse and getattr(self.prefix, "request", None) is not None:
            if self.prefix.request == key:
                tokens = self.prefix.ids
            else:
                from batch.tekken import tail_ids

                tokens = tail_ids(self, key, self.prefix)
        if tokens is None:
            tokens = self.encode(text, effort)
        # Hidden reasoning consumes the same budget as the visible answer.
        # An explicit limit always remains strict, even at the last position.
        if limit is None:
            limit = min(4096, max(1, self.context - len(tokens)))
        if type(limit) is not int or limit < 1 or len(tokens) + limit > self.context:
            raise ValueError(
                f"{len(tokens)} input + {limit} output exceeds 1..{self.context} tokens"
            )
        first, cached = self.prompt(tokens, reuse, limit)
        if reuse and hasattr(self.prefix, "request"):
            self.prefix.request = key
        out = [first]
        ttft = time.perf_counter()
        extra = self.decode(out, limit)
        stop = time.perf_counter()
        # Hide reasoning tokens from the normal answer, including truncated spans.
        visible = []
        thought = False
        reasoning = 0
        for t in out:
            if t == self.start:
                thought = True
            elif t == self.end:
                thought = False
            elif t != self.eos:
                if thought:
                    reasoning += 1
                else:
                    visible.append(t)
        info = {
            "text": self.tok.decode(visible),
            "input_tokens": len(tokens),
            "cached": cached,
            "prefix_reuse_pct": round(100 * cached / len(tokens), 4),
            "output_tokens": len(out),
            "visible_tokens": len(visible),
            "reasoning_tokens": reasoning,
            "finish": "eos" if out[-1] == self.eos else "length",
            "ttft_ms": round(1000 * (ttft - start), 3),
            "decode_ms": round(1000 * (stop - ttft), 3),
            "decode_tps": round((len(out) - 1) / max(1e-8, stop - ttft), 3),
            "sha256": hashlib.sha256(
                bytes(torch.tensor(out, dtype=torch.int32).numpy())
            ).hexdigest(),
        }
        info.update(extra)
        if getattr(self, "residency", None):
            info.update(self.residency.metrics())
        if raw:
            info["ids"] = out
        return info

    def decode(self, out, limit):
        while len(out) < limit and out[-1] != self.eos:
            out.append(self.model.step(out[-1]))
        return {}

    context = CONTEXT

    def prompt(self, tokens, reuse, limit):
        m = self.model
        cached = 0
        if reuse and self.prefix and tokens[: len(self.prefix[0])] == self.prefix[0]:
            saved, snapshot, first = self.prefix
            cached = len(saved)
            for dst, src in zip(m.state, snapshot, strict=True):
                dst.copy_(src)
            m.lib.restore(cached)
            m.pos = cached
        else:
            self.prefix = None
            m.reset()
        for i in range(cached, len(tokens)):
            first = m.step(tokens[i], i == len(tokens) - 1)
        if reuse and cached != len(tokens):
            self.prefix = tokens, [t.clone() for t in m.state], first
            sync()
        return first, cached


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(30)
        try:
            request = json.loads(self.rfile.readline(32 * 1024 * 1024))
            op = request.get("op")
            if op == "status":
                out = {
                    "state": "ready",
                    "mtp_policy": getattr(self.server.session, "default_policy", None)
                    if getattr(self.server.session, "spec", None)
                    else None,
                    "mtp_depth": self.server.session.model.mtp_depth
                    if getattr(self.server.session, "spec", None)
                    else 0,
                    "model": self.server.session.model.root.name,
                    "context": self.server.session.context,
                    "kv_capacity": {
                        str(i): cache.limit
                        for i, cache in getattr(
                            self.server.session.model, "indices", {}
                        ).items()
                    },
                    "mean_expert_slots": self.server.session.model.resident_average,
                    "lossless_dense_mask": self.server.session.model.compact,
                    "peer_index_rows": (
                        self.server.session.spec.mirror.cut
                        if getattr(self.server.session, "spec", None)
                        else 0
                    ),
                    "auto_slots": bool(
                        getattr(self.server.session, "auto_slots", None)
                    ),
                    "mtp": getattr(self.server.session, "spec", None) is not None,
                    "free_MiB": [
                        torch.cuda.mem_get_info(i)[0] // 2**20 for i in (0, 1)
                    ],
                }
            elif op == "ask":
                depth = request.get("mtp_depth")
                session = self.server.session
                if depth is not None and (
                    type(depth) is not int
                    or not 0 <= depth <= session.model.mtp_depth
                    or not hasattr(session, "request_depth")
                ):
                    raise ValueError("MTP depth exceeds server capacity or is invalid")
                policy = request.get("mtp_policy")
                if policy is None:
                    policy = getattr(session, "default_policy", "margin")
                profile = request.get("mtp_profile", False)
                cut = request.get("mtp_cut")
                mask = request.get("mtp_features", 3)
                if (
                    policy not in ("margin", "cost")
                    or type(profile) is not bool
                    or cut not in (None, 98304, 131072, 163840, 196608, 229376)
                    or (cut is not None and type(cut) is not int)
                    or type(mask) is not int
                    or mask not in range(4)
                ):
                    raise ValueError("invalid MTP options")
                if getattr(session, "spec", None) and (
                    mask != 3 or getattr(session, "wide_mask", 3) != 3
                ):
                    import ctypes

                    select = session.model.lib.verify_features
                    select.restype = ctypes.c_char_p
                    err = select(mask)
                    if err:
                        raise RuntimeError(err.decode())
                    session.wide_mask = mask
                session.request_policy = policy
                session.request_profile = profile
                session.request_cut = cut
                refresh = request.get("refresh", False)
                if refresh:
                    self.server.session.prefix = None
                session.request_depth = depth
                try:
                    out = session.ask(
                        request["text"],
                        request.get("limit"),
                        request.get("effort", "low"),
                        refresh or request.get("reuse", False),
                    )
                    if depth == 0:
                        out["mtp_depth"] = 0
                finally:
                    session.request_depth = None
                    session.request_policy = getattr(
                        session, "default_policy", "margin"
                    )
                    session.request_profile = False
                    session.request_cut = None
            elif op == "bench":
                from bench import benchmark

                out = benchmark(self.server.session)
            else:
                raise ValueError("unknown request")
        except (ValueError, KeyError, RuntimeError, TypeError, OSError) as exc:
            self.server.session.prefix = None
            out = {"error": str(exc)}
        self.wfile.write(json.dumps(out, ensure_ascii=False).encode() + b"\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--host-node", type=int)
    parser.add_argument("--classic", action="store_true")
    parser.add_argument("--spec-limit", type=int)
    parser.add_argument("--mtp-depth", type=int, choices=range(1, 6))
    parser.add_argument(
        "--context",
        type=int,
        choices=(262144, 524288),
        help="default 524288 with adaptive slots",
    )
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--no-overlap", action="store_true")
    args = parser.parse_args()
    if args.context is None:
        custom = args.classic or args.slots is not None or args.spec_limit is not None
        args.context = 262144 if custom else 524288
    jumbo = args.context > 262144
    if args.mtp_depth is None:
        args.mtp_depth = 5 if jumbo else 2
    if jumbo and (
        args.classic or args.slots is not None or args.spec_limit is not None
    ):
        parser.error("512K uses adaptive slots and the full MTP range")
    if args.spec_limit is None:
        args.spec_limit = args.context
    if jumbo:
        from engine import native, validate

        lib = native()
        if (
            validate(Path(args.root))["max_position_embeddings"] < args.context
            or not hasattr(lib, "max_positions")
            or lib.max_positions() < args.context
        ):
            parser.error("512K requires matching weights and a rebuilt SM75 backend")
    STATE.mkdir(exist_ok=True, parents=True, mode=0o700)
    import fcntl

    lock = (STATE / "server.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = STATE / "control.sock"
    path.unlink(missing_ok=True)
    profile = load_profile(
        STATE / "profile.json"
        if args.classic
        else Path(__file__).parent / "results" / "calibrated.json"
    )
    # Respect the same host reservation queue used by the local Qwen worker.
    host = Path(__file__).resolve().parents[2] / "local-model-router"
    if (host / "gpu_priority.py").exists() and Path(
        "/run/gpu-mining/control.sock"
    ).exists():
        sys.path.insert(0, str(host))
        import gpu_priority

        pair = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if not all(i.startswith("GPU-") for i in pair):
            raise RuntimeError("Use the turimper launcher to resolve physical UUIDs")
        lease = ExitStack()
        atexit.register(lease.close)
        lease.enter_context(
            gpu_priority.acquire(pair, gpu_priority.ROUTER, "Turimper NemoChonk", 120)
        )
        lease.enter_context(gpu_priority.mining_pause(pair))
        for _ in range(60):
            if all(torch.cuda.mem_get_info(i)[0] > 20.99 * 2**30 for i in (0, 1)):
                break
            time.sleep(0.5)
    fast = not args.classic
    capacity = args.slots if args.slots is not None else (304 if fast else 368)
    if jumbo:
        capacity = 256
    engine = Engine(
        args.root,
        capacity,
        not args.no_graph,
        not args.no_overlap,
        profile,
        extended=fast,
        accelerated=fast,
        striped=fast,
        paged=fast,
        elastic=fast,
        host_node=args.host_node if fast else None,
        compact=31 if fast else 0,
        mtp_depth=args.mtp_depth,
    )
    if args.classic:
        session = Session(engine)
    else:
        from batch.session import BatchedSession

        engine.gather_blocks = 0
        engine.share_min = 32
        engine.share_limit = 1024
        engine.prefetch_profile = load_profile(
            Path(__file__).parent / "results" / "documents.json"
        )
        session = BatchedSession(engine, args.spec_limit)
        session.context = args.context
        session.default_policy = session.request_policy = "cost" if jumbo else "margin"
        if jumbo:
            session.extended_slots = 272
            session.decode_slots = 304
        session.wave_order = 0
        session.batch_maps = True
        session.split_index = True
        session.defer_growth = True
        if args.slots is None:
            session.auto_slots = (328, 320, 344)
            session.wave_chunk = 6144
            session.mid_chunk = 8192
            session.windowed_mtp = True
            session.restore_slots = 320
        # Prime CUDA, cuBLAS and the regular verification graphs before ready.
        # Release the synthetic prefix and restore the calibrated working set.
        for n in (128, 3840, 1337):
            session.ask(" x" * n, limit=16, reuse=False)
        session.prefix = None
        engine.residency.before_prefill()
        engine.place(engine.prefetch_profile)
        engine.reset()
        engine.clear_hist()
        sync()
        torch.cuda.empty_cache()
    try:
        with socketserver.UnixStreamServer(str(path), Handler) as server:
            server.session = session
            print("NemoChonk listening", path, flush=True)
            server.serve_forever()
    finally:
        path.unlink(missing_ok=True)
