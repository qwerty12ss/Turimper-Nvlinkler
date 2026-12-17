# Modified for the single-request SM75 FP8 TP2 benchmark. See SOURCES.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from .dflash2_sm75 import (
    Sm75DFlash2MLP,
    Sm75DFlash2ResidualNorm,
    dflash2_sm75_residual_gain,
    should_enable_dflash2_sm75,
)
from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import maybe_prefix

logger = init_logger(__name__)


@triton.jit
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
    mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    x_row = x_ptr + row * x_stride_row
    accumulator = (
        tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)

    for tap in tl.static_range(1, TAPS):
        tap_mask = mask & (position >= tap)
        coefficient = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_stride_tap + groups,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + (row - tap) * x_stride_row + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += coefficient * x

    tl.store(
        output_ptr + row * output_stride_row + channels,
        accumulator,
        mask=mask,
    )


def dflash2_grouped_conv_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    output_fp32: bool,
) -> torch.Tensor:
    num_rows, num_channels = x.shape
    output = torch.empty_like(x, dtype=torch.float32 if output_fp32 else x.dtype)
    if num_rows == 0:
        return output

    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _dflash2_grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
        num_warps=4,
    )
    return output


def dflash2_grouped_conv_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    output_fp32: bool,
) -> torch.Tensor:
    return torch.empty_like(x, dtype=torch.float32 if output_fp32 else x.dtype)


direct_register_custom_op(
    op_name="dflash2_grouped_conv",
    op_func=dflash2_grouped_conv_impl,
    fake_impl=dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    output_fp32: bool,
) -> torch.Tensor:
    return torch.ops.vllm.dflash2_grouped_conv(
        x, delta, base, block_size, group_size, output_fp32
    )


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if output_dtype is None:
        output_dtype = hidden_states.dtype
    if hidden_states.is_cuda:
        if output_dtype not in (hidden_states.dtype, torch.float32):
            raise ValueError(
                "DFlash2 CUDA grouped convolution only supports input or FP32 output."
            )
        return dflash2_grouped_conv(
            hidden_states,
            delta,
            base,
            block_size,
            group_size,
            output_dtype is torch.float32,
        )
    compute_dtype = (
        torch.float32
        if output_dtype is torch.float32 and hidden_states.dtype is torch.float16
        else hidden_states.dtype
    )
    blocks = hidden_states.to(compute_dtype).unflatten(-1, (num_groups, group_size))
    coefficients = (
        base.to(compute_dtype).view(1, taps, num_groups, group_size)
        + delta.to(compute_dtype).unsqueeze(-1)
    )
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2).to(output_dtype)


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
            output_dtype,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1, output_dtype)


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.use_sm75_transport = quant_config is None and should_enable_dflash2_sm75(
            config, vllm_config.model_config.dtype
        )
        if self.use_sm75_transport:
            runtime_dtype = vllm_config.model_config.dtype
            self.self_attn.output_input_scale = dflash2_sm75_residual_gain()
            self.input_layernorm = Sm75DFlash2ResidualNorm(
                config.hidden_size, config.rms_norm_eps, runtime_dtype
            )
            self.post_attention_layernorm = Sm75DFlash2ResidualNorm(
                config.hidden_size, config.rms_norm_eps, runtime_dtype
            )
            self.mlp = Sm75DFlash2MLP(self.mlp)
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            # Query tokens per request: the bonus token plus the mask tokens.
            block_size=1 + speculative_config.num_speculative_tokens,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        residual_dtype = torch.float32 if self.use_sm75_transport else None
        hidden_states = self.attention_conv.finish(
            hidden_states, coefficients, residual_dtype
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(
            hidden_states, coefficients, residual_dtype
        )
        return hidden_states, residual


@triton.jit
def _dflash2_score_edges_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    output_ptr,
    anchor_stride,
    vocab_size,
    EXTRA19: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    ADD_UNARY: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    position = tl.program_id(0)
    req_idx = position // NUM_STEPS
    step = position % NUM_STEPS
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    k_mask = k < TOP_K
    r_mask = r < RANK
    candidate_ids = tl.load(
        candidate_ptr + position * TOP_K + k, mask=k_mask, other=0
    ).to(tl.int64)
    pos_hidden = position
    first = step == 0
    if EXTRA19:
        pos_hidden = req_idx * 7 + tl.where(step >= 7, step - 7, step)
        first = first | (step == 7)
    if first:
        # The predecessor for the first step is the anchor token.
        anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
        anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
        predecessor_ids = tl.zeros_like(candidate_ids) + anchor
    else:
        predecessor_ids = tl.load(
            candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0
        ).to(tl.int64)

    unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
    hidden = tl.load(hidden_ptr + pos_hidden * RANK + r, mask=r_mask, other=0.0)
    mask = k_mask[:, None] & r_mask[None, :]
    predecessors = tl.load(
        predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    successors = tl.load(
        successor_ptr + candidate_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
    edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
    edges = edges.to(tl.float32)
    if ADD_UNARY:
        edges = unary[None, :].to(tl.float32) + edges
    tl.store(
        output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
        edges,
        mask=k_mask[:, None] & k_mask[None, :],
    )


def _score_edges_output(candidate_ids: torch.Tensor) -> torch.Tensor:
    num_reqs, steps, top_k = candidate_ids.shape
    return candidate_ids.new_empty((num_reqs, steps, top_k, top_k), dtype=torch.float32)


def dflash2_score_edges_impl(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    add_unary: bool = True,
) -> torch.Tensor:
    output = _score_edges_output(candidate_ids)
    num_reqs, steps, top_k = candidate_ids.shape
    if num_reqs * steps == 0:
        return output
    vocab_size, rank = predecessor_table.shape
    _dflash2_score_edges_kernel[(num_reqs * steps,)](
        predecessor_table,
        successor_table,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids,
        output,
        anchor_token_ids.stride(0),
        vocab_size,
        EXTRA19=steps==9 and top_k==16 and hidden.numel()==num_reqs*7*rank,
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        ADD_UNARY=add_unary,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
        num_warps=4,
    )
    return output


def dflash2_score_edges_fake(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    add_unary: bool = True,
) -> torch.Tensor:
    return _score_edges_output(candidate_ids)


direct_register_custom_op(
    op_name="dflash2_score_edges",
    op_func=dflash2_score_edges_impl,
    fake_impl=dflash2_score_edges_fake,
)


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    if candidate_ids.is_cuda:
        return torch.ops.vllm.dflash2_score_edges(
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )
    return _score_edges_reference(
        predecessor_table,
        successor_table,
        candidate_ids,
        unary_logits,
        hidden,
        anchor_token_ids,
        top_k,
    )


def _score_edges_reference(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    # A request still in chunked prefill anchors on its next prompt token, which
    # can lie past the draft vocabulary (an audio placeholder, say). Its draft is
    # discarded, so only keep the codebook lookup in range.
    anchor_token_ids = anchor_token_ids.clamp(0, predecessor_table.shape[0] - 1)
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits.float()[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
        shard_codebooks: bool,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.post_softcap: float | None = None
        tp_size = get_tensor_model_parallel_world_size()
        # Keep the original Triton dot path for ranks that cannot be sharded
        # into full tensor-core fragments.
        self.shard_codebooks = shard_codebooks and tp_size > 1 and rank % (16 * tp_size) == 0
        self.tp2_selector = self.shard_codebooks and tp_size == 2
        self.local_rank_width = rank // tp_size if self.shard_codebooks else rank
        self.feature_offset = (
            get_tensor_model_parallel_rank() * self.local_rank_width
            if self.shard_codebooks
            else 0
        )
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, self.local_rank_width, dtype=params_dtype),
            requires_grad=False,
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, self.local_rank_width, dtype=params_dtype),
            requires_grad=False,
        )
        if self.shard_codebooks:
            for codebook in (self.predecessor_codebook, self.successor_codebook):
                set_weight_attrs(codebook, {"weight_loader": self.load_codebook_shard})
            logger.info(
                "DFlash2 selector TP-sharded codebooks: %d of %d features, %d bytes per GPU",
                self.local_rank_width, rank,
                2 * self.predecessor_codebook.numel() * self.predecessor_codebook.element_size(),
            )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def load_codebook_shard(
        self, parameter: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        local_weight = loaded_weight.narrow(1, self.feature_offset, self.local_rank_width)
        parameter.data.copy_(local_weight)

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        if self.shard_codebooks:
            local_hidden = hidden.narrow(-1, self.feature_offset, self.local_rank_width)
            partial_edges = torch.ops.vllm.dflash2_score_edges(
                self.predecessor_codebook,
                self.successor_codebook,
                candidate_ids,
                unary_logits,
                local_hidden,
                anchor_token_ids,
                False,
            )
            if self.tp2_selector:
                # Registering the custom AR graph buffer fails with expandable
                # segments on SM75. Only these FP32 edge scores need NCCL.
                group = get_tp_group()
                comm = getattr(group.device_communicator, "pynccl_comm", None)
                edges = comm.all_reduce(partial_edges) if comm is not None else None
                if edges is None:
                    edges = partial_edges.clone()
                    torch.distributed.all_reduce(edges, group=group.device_group)
            else:
                edges = tensor_model_parallel_all_reduce(partial_edges)
            scores = unary_logits.float().unsqueeze(-2) + edges
        else:
            scores = _score_edges(
                self.predecessor_codebook,
                self.successor_codebook,
                candidate_ids,
                unary_logits,
                hidden,
                anchor_token_ids,
                self.top_k,
            )
        if self.post_softcap is not None:
            cap = self.post_softcap
            scores = torch.tanh(scores / cap) * cap
        return scores


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        if self.layers and self.layers[0].use_sm75_transport:
            runtime_dtype = vllm_config.model_config.dtype
            self.hidden_norm = Sm75DFlash2ResidualNorm(
                self.config.hidden_size, self.config.rms_norm_eps, runtime_dtype
            )
            self.norm = Sm75DFlash2ResidualNorm(
                self.config.hidden_size, self.config.rms_norm_eps, runtime_dtype
            )
            logger.info("Enabled native DFlash2 BF16 transport for SM75.")
        draft_config = self.config.dflash_config
        self.target_embed_norm: nn.Module | None = None
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        # Without its own tag the selector shares the draft head's compile cache.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(__import__("os").getenv("HYBRID_KTOP",str(draft_config["selector_top_k"]))),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
                shard_codebooks=(
                    (
                        vllm_config.model_config.architecture == "Qwen4ExpForConditionalGeneration"
                        and vllm_config.parallel_config.tensor_parallel_size == 8
                    )
                    or (
                        vllm_config.model_config.architecture in (
                            "Qwen4ExpForConditionalGeneration",
                            "Qwen4MoeForConditionalGeneration",
                        )
                        and vllm_config.parallel_config.tensor_parallel_size == 2
                        and vllm_config.additional_config.get("q4_selector_tp2", False)
                    )
                ),
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = super().embed_input_ids(input_ids)
        if self.target_embed_norm is not None:
            embeddings = self.target_embed_norm(embeddings).to(self.mask_embedding.dtype)
        return embeddings * self.input_embedding_scale


    def forward(self,input_ids,positions,input_embeds=None):
        # H12T. Only DFlash2, full single-request SM75 graph with K7.
        import transport12
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        result = transport12.fast(self,positions,input_embeds)
        if result is not None:
            return result
        return super().forward(input_ids,positions,input_embeds)

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        if self.layers and self.layers[0].use_sm75_transport:
            return self.hidden_norm(context_states)
        return super()._normalize_context_states(context_states)

    def initialize_sm75_transport(self) -> None:
        """Finish SM75 scale setup once row-parallel weights have loaded."""
        for layer in self.layers:
            if layer.use_sm75_transport:
                assert isinstance(layer.mlp, Sm75DFlash2MLP)
                layer.mlp.initialize_down_projection_bound()


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = DFlash2SpeculatorConfig

    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        softcap_mode = draft_config.get("selector_softcap_mode", "before_correction")
        if softcap_mode not in ("before_correction", "after_correction"):
            raise ValueError(f"Unknown DFlash2 selector_softcap_mode: {softcap_mode}")
        if softcap > 0 and softcap_mode == "after_correction":
            self.model.candidate_selector.post_softcap = softcap

        # Candidates index the selector codebooks and must be valid target IDs.
        target = vllm_config.model_config
        vocab_size = target.get_vocab_size()
        processor_cls = LogitsProcessor
        if target.hf_config.model_type == "inkling2_loop":
            from vllm.models.inkling2.nvidia.model import Inkling2LogitsProcessor

            vocab_size = target.hf_text_config.vocab_size
            processor_cls = Inkling2LogitsProcessor
        self.candidate_logits_processor = processor_cls(
            min(vocab_size, self.config.vocab_size),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=(
                softcap if softcap > 0 and softcap_mode == "before_correction" else None
            ),
        )
        if target.hf_config.model_type == "inkling2_loop":
            self.candidate_logits_processor.head_dtype = target.head_dtype
        import os
        limit = int(os.getenv("HYBRID_VOCAB","0"))
        if limit:
            assert limit in (81920,90112,98304) and target.get_vocab_size()==248320
            self.candidate_logits_processor._q4_draft_shortlist=limit
            print("K7 proposal-only shortlist",limit,flush=True)

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.candidate_logits_processor.get_top_k_tokens(
            self.lm_head, hidden_states, self.model.candidate_selector.top_k
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        self.model.initialize_sm75_transport()
        import stage13
        stage13.setup(self.model)


EntryClass = DFlash2Qwen3ForCausalLM
