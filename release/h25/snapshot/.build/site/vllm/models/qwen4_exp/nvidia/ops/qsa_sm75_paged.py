# Modified for the single-request SM75 FP8 TP2 benchmark. See SOURCES.md.
# SPDX-License-Identifier: Apache-2.0
"""Dispatch cghgoe's SM75 paged QSA kernel from GitHub issue #279."""

from functools import lru_cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _load_extension():
    try:
        from . import qwen4_sm75_qsa_paged
    except ImportError as exc:
        logger.warning("SM75 paged QSA extension unavailable: %s", exc)
        return None
    return qwen4_sm75_qsa_paged


@lru_cache(maxsize=None)
def _fp8_lut(device: torch.device, nvfp4: bool) -> torch.Tensor:
    # Match Triton's E4M3 byte decode, whose scale is folded into the launch.
    codes = torch.arange(256, dtype=torch.int16, device="cpu")
    if nvfp4:
        return codes.to(torch.uint8).view(torch.float8_e4m3fn).half().to(device)
    bits = ((codes & 0x80) << 8) | ((codes & 0x78) << 7) | ((codes & 7) << 7)
    return bits.view(torch.float16).to(device)


# Keep the module and device LUT alive for the lifetime of every captured graph.
_graph_resources = {}


def prepare_graph_verify(device: torch.device) -> None:
    if device not in _graph_resources:
        extension = _load_extension()
        if extension is not None:
            _graph_resources[device] = (extension, _fp8_lut(device, False))


def _aligned_caches(key_cache, value_cache) -> bool:
    for cache in (key_cache, value_cache):
        if cache.data_ptr() % 16 or any(
            stride * cache.element_size() % 16 for stride in cache.stride()[:3]
        ):
            return False
    return True


def graph_verify_available(device, key_cache, value_cache) -> bool:
    return device in _graph_resources and _aligned_caches(key_cache, value_cache)


def launch_paged_wmma(
    query,
    key_cache,
    value_cache,
    indices,
    block_table,
    token_to_req,
    partial_output,
    partial_lse,
    output,
    output_gate,
    softmax_scale,
    output_scale,
    num_splits,
    return_lse,
    *,
    graph_verify=False,
):
    if key_cache.dtype not in (torch.uint8, torch.float16):
        return False
    if num_splits > (indices.shape[1] - 1 + 31) // 32:
        return False
    if not _aligned_caches(key_cache, value_cache):
        return False
    if graph_verify:
        resources = _graph_resources.get(query.device)
        if resources is None:
            return False
        extension, lut = resources
        if torch.cuda.is_current_stream_capturing():
            print("Q4 captured FP8 WMMA K7 splits", num_splits, flush=True)
    else:
        extension = _load_extension()
        if extension is None:
            return False
        lut = (
            _fp8_lut(query.device, key_cache.shape[-1] == 144)
            if key_cache.dtype == torch.uint8
            else query.new_empty(0)
        )
    if graph_verify and __import__("os").getenv("HYBRID_COOP") == "1":
        import coop75
        coop75.dispatch(query, key_cache, value_cache, indices, block_table,
                        partial_output, partial_lse, softmax_scale, output_scale)
        return True
    extension.qsa_attn_wmma_launch(
        query, key_cache, value_cache, indices, block_table, token_to_req,
        partial_output, partial_lse, output, output_gate, softmax_scale,
        output_scale, num_splits, return_lse, lut, True,
    )
    if not graph_verify:
        logger.info_once("SM75 H5 bank XOR + pair75 + reuse, QSA prefill")
    return True
