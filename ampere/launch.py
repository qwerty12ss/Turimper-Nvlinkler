"""Qwen4 FP8, Marlin and DFlash2 on a single NVLink pair of SM86 cards."""
import json
import os
import subprocess
import sys

from .build import verify

# Server profile K -> completion headroom at that size, KV bytes per rank.
PROFILES = {
    256: (65536, 2452619264),
    512: (16384, 4089446400),
}


def launch(args, out, port, key):
    overlay = args.overlay.resolve(strict=True)
    tree = "T" in args.arm
    routes = "R" in args.arm
    verify(overlay, tree=tree or routes)
    optimized = args.arm != "A"
    profile = args.profile_k or max(256, args.context)
    large = profile == 512
    extra, kv = PROFILES[profile]
    window = profile * 1024 + extra
    settings = dict(
        CUDA_DEVICE_ORDER="PCI_BUS_ID", TORCH_CUDA_ARCH_LIST="8.6",
        NCCL_P2P_DISABLE="0", NCCL_P2P_LEVEL="NVL",
        Q4_SM86_WINDOW=str(window), Q4_SM86_QSA=str(int(optimized)),
        Q86_HOST_EMB=str(int(large)),
        HYBRID_VOCAB="98304" if optimized else "0",
        VLLM_KV_CACHE_LAYOUT="BLNHC", VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="32",
        VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_NO_USAGE_STATS="1",
        OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
    )
    if tree or routes:
        settings.update(Q4_SM86_LIBRARY=str(overlay / "libsm86.so"),
                        Q4_SM86_ROUTES=str(int(routes)), HYBRID_TREE=str(int(tree)))
    if tree:
        # Only the Triton GDN path restores sibling-specific recurrent state.
        settings.update(VLLM_GDN_DECODE_KERNEL="triton", Q4_TREE_REPORT=str(out))
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HYBRID_", "Q4_", "VLLM_SM75_"))}
    env.update(settings)
    # Release the preflight process's CUDA context before allocating the KV cache.
    subprocess.run([sys.executable, "-m", "ampere.pair"], env=env, check=True)
    env["VLLM_API_KEY"] = key
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
    spec = dict(method="dflash", num_speculative_tokens=7, model=str(args.draft),
                attention_backend="TRITON_ATTN", kv_cache_dtype="bfloat16",
                draft_sample_method="greedy", enable_adaptive_verification=False)
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.target),
        "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "q4-fp8",
        "--tensor-parallel-size", "2", "--dtype", "bfloat16",
        "--quantization", "fp8", "--moe-backend", "marlin", "--kv-cache-dtype", "fp8",
        "--max-model-len", str(window), "--gpu-memory-utilization", "0.96",
        "--kv-cache-memory-bytes", str(kv),
        "--max-num-seqs", "1", "--max-num-batched-tokens", "2048" if large else "4096",
        "--enable-chunked-prefill", "--no-enable-prefix-caching",
        "--no-enable-extensible-kv-cache", "--kernel-config.enable_jit_warmup=false",
        "--engram-config", '{"cpu_offload":true,"disk_offload":false}',
        "--offload-backend", "uva", "--cpu-offload-gb", "4",
        "--cpu-offload-params", "visual", *(["embed_tokens"] if large else []),
        "--mm-processor-cache-gb", "0", "--enable-prompt-tokens-details",
        "--limit-mm-per-prompt", '{"image":1,"video":0,"audio":0}',
        "--mm-processor-kwargs", '{"size":{"shortest_edge":65536,"longest_edge":1048576}}',
        "--reasoning-parser", "qwen4", "--trust-remote-code",
        "--speculative-config", json.dumps(spec),
        "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
    ]
    if optimized:
        cmd += ["--additional-config", '{"q4_selector_ampere":true,"q4_greedy_sm86":true}']
    else:
        cmd.append("--disable-custom-all-reduce")
    (out / "env.json").write_text(json.dumps(settings, indent=2))
    return cmd, env
