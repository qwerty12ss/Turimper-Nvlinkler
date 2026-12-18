"""Validate the exact tensor ABI before handing memory to CUDA."""

import json
import struct
from pathlib import Path


def check_index(root: Path, pattern: str):
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
    if set(index.values()) != files:
        raise ValueError("Expected four official consolidated shards")
    meta = {}
    for file in files:
        with (root / file).open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > 64 << 20:
                raise ValueError("Unexpected header length")
            for name, val in json.loads(f.read(length)).items():
                if name == "__metadata__":
                    continue
                if index.get(name) != file or name in meta:
                    raise ValueError(f"Bad index for {name}")
                meta[name] = val["dtype"], tuple(val["shape"])

    def expect(name, *dims, dtype="BF16"):
        if meta.get(name) != (dtype, dims):
            raise ValueError(f"{name} expected {dtype}{dims}, got {meta.get(name)}")

    for s in ["tok_embeddings.weight", "output.weight"]:
        expect(s, 262144, 3072)
    expect("norm.weight", 3072)
    expect("wide_residual_readout.read_logit", 3)
    for i, typ in enumerate(pattern):
        if typ == "E":
            continue
        prefix = f"layers.{i}."

        def need(s, *dims, prefix=prefix, **kw):
            expect(prefix + s, *dims, **kw)

        def connection(kind):
            need(kind + "_norm.weight", 3072)
            for s in [
                "reader.read_logit",
                "writer.write_logit",
                "writer.discount.retention_logit",
            ]:
                need(kind + "_connection." + s, 3)

        if typ in "M*":
            connection("attention")
            for s, size in zip(
                "qkv", (3072, 9216, 4608) if typ == "M" else (4096, 256, 256)
            ):
                need(f"attention.w{s}.weight", size, 3072)
                if typ == "M":
                    need(f"attention.{s}_conv1d.weight", size, 4)
            need("attention.wo.weight", 3072, 1536 if typ == "M" else 4096)
            if typ == "M":
                need("attention.wo_gate.weight", 1536, 3072)
                need("attention.w_decay.weight", 24, 3072)
                need("attention.w_beta.weight", 72, 3072)
                need("attention.decay.A_log", 24)
                need("attention.decay.dt_bias", 24)
                need("attention.o_norm.weight", 1536)
        moe = pattern[i + 1 : i + 2] == "E"
        if typ == "-" or moe:
            connection("ffn")
            proj, width = ("shared_experts.", 4096) if moe else ("ffn.ffn.", 12288)
            need(proj + "w1.weight", width, 3072)
            need(proj + "w2.weight", 3072, width)
        if moe:
            need("shortcut_moe_reader.read_logit", 3)
            need("shortcut_moe_pre_norm.weight", 3072)
            need("gate.weight", 512, 3072)
            need("router_biases", 512, dtype="F32")
            need("routed_expert_down_proj.weight", 768, 3072)
            need("routed_expert_up_proj.weight", 3072, 768)
            need("routed_expert_norm.weight", 768)
            for e in range(512):
                for w, m, n in [("w1", 4096, 768), ("w2", 768, 4096)]:
                    name = f"experts.{e}.{w}.weight"
                    need(name, m, n // 2, dtype="U8")
                    need(name + "_scale", m, n // 32, dtype="U8")
    return index
