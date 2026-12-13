"""Compare each BF16 branch to its isolated linear history on SM86."""
from unittest.mock import patch

import torch


def verify_paths():
    import wide
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update as recurrent,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_compress_groups_with_ratio
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import expand_qsa_block_indices
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    torch.manual_seed(331)
    paths = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 4], [0, 1, 3, 5],
             [0, 2, 4, 6], [0, 2, 4, 6, 7]]
    for row, path in enumerate(paths):
        wide.tree[row, :len(path)] = ints(path)
        wide.tree[row, 8] = path[-2] if row else -1
        wide.tree[row, 9] = len(path) - 1
    q, k, v = rand(1, 8, 4, 128), rand(1, 8, 4, 128), rand(1, 8, 8, 128)
    a, b = rand(8, 8), rand(8, 8)
    coeff, bias = rand(8).float(), rand(8)
    initial = rand(9, 8, 128, 128).float()
    slots = ints([list(range(1, 9))])

    def run(path):
        n = len(path)
        return recurrent(coeff, a[path], b[path], bias, q[:, path], k[:, path], v[:, path],
                         initial_state=initial.clone(), cu_seqlens=ints([0, n]),
                         ssm_state_indices=slots[:, :n], num_accepted_tokens=ints([1]),
                         use_qk_l2norm_in_kernel=True)

    out, state = run(list(range(8)))
    with patch.object(wide, "active", return_value=False):
        for i, path in enumerate(paths):
            ref, linear = run(path)
            torch.testing.assert_close(out[:, i], ref[:, -1], rtol=0, atol=0)
            torch.testing.assert_close(state[i + 1], linear[len(path)], rtol=0, atol=1e-6)
    print("GDN: eight BF16 outputs and FP32 states match isolated histories")

    x, weights = rand(8, 512), rand(512, 4)
    history = rand(2, 16, 512).transpose(1, 2)

    def convolutions(path):
        n = len(path)
        loc = ints([0, n])
        a = causal_conv1d_update(
            x[path], history.clone(), weights, activation="silu",
            conv_state_indices=ints([1]), num_accepted_tokens=ints([1]),
            query_start_loc=loc, max_query_len=n,
        )
        b = torch.zeros_like(a)
        ple_conv(x[path], b, history.clone(), weights, ints([1]), None, mode="spec",
                 dilation=2, query_start_loc=loc, num_accepted_tokens=ints([1]),
                 spec_query_len=n)
        return a, b

    conv, ple = convolutions(list(range(8)))
    with patch.object(wide, "active", return_value=False):
        for i, path in enumerate(paths):
            linear_conv, linear_ple = convolutions(path)
            torch.testing.assert_close(conv[i], linear_conv[-1], rtol=0, atol=0)
            torch.testing.assert_close(ple[i], linear_ple[-1], rtol=0, atol=0)
    print("GDN and PLE convolutions: all eight histories match")

    raw, ring = rand(8, 1, 128), rand(1, 16, 1, 128)
    for base in range(32, 36):
        logical = torch.arange(base, base + 8, dtype=torch.long, device="cuda")
        positions = base + wide.tree[:, 9].long()
        pooled, _ = qsa_compress_groups_with_ratio(
            raw, positions[:, None, None].expand(-1, 1, 3), ring, ints([[0]]),
            ints([0] * 8), ints([0, 8]), logical, logical // 4, 4,
        )
        visible = ((positions + 1) // 4).int()
        blocks = ints([list(range(16))] * 8)
        indices = torch.empty((8, 68), device="cuda", dtype=torch.int32)
        expand_qsa_block_indices(blocks, positions, visible, 4, 64, indices)
        for i, path in enumerate(paths):
            history = [ring[0, j % 16] for j in range(base - 3, base)]
            history.extend(raw[j] for j in path)
            ref = torch.stack(history[-4:]).float().mean(0).bfloat16()
            torch.testing.assert_close(pooled[i], ref, rtol=0, atol=0)
            assert indices[i, -1].item() == base + len(path)
            expected = list(range(base)) + [base + j for j in path]
            assert indices[i, :len(expected)].tolist() == expected
    print("QSA: 32 compression and visibility checks passed")
