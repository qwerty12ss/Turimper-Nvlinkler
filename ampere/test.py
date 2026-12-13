"""GPU regression tests for the pinned SM86 overlay. No model weights required."""
import argparse
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .build import verify
from .pair import check


def rejection():
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import _verify_greedy_ids_kernel

    for n in range(2, 9):
        target = torch.arange(n, device="cuda", dtype=torch.int64) + 131099
        indices = torch.arange(n, device="cuda", dtype=torch.int32) * 2
        for pos in range(n):
            ids = torch.zeros(2 * n, device="cuda", dtype=torch.int32)
            ids[indices[1:]] = target[:-1].int()
            if pos < n - 1:
                ids[indices[pos + 1]] += 1
            sampled = target.new_empty(8)
            count = ids.new_empty(1)
            _verify_greedy_ids_kernel[(1,)](
                target, ids, indices, sampled, count, n, 8, 8, num_warps=1,
            )
            assert count.item() == pos + 1
            assert sampled.tolist() == target[:pos + 1].tolist() + [-1] * (7 - pos)
    print("All 35 K1–K7 rejection and complete acceptance cases passed")


def candidates():
    from vllm.model_executor.layers import logits_processor as lp

    with patch.object(lp, "get_current_vllm_config", return_value=SimpleNamespace(model_config=None)):
        processor = lp.LogitsProcessor(248320)
    processor._q4_draft_shortlist = 98304
    hidden = torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16)
    hidden[0, 0] = 1
    # Simulate the peer's packed top-2. Include IDs beyond the BF16 exact range.
    for start, high, peer in [(0, 98303, 248319), (124160, 248319, 98303)]:
        weights = hidden.new_zeros((124160, 2048))
        weights[high - start, 0] = 8
        weights[98304 if not start else 23295, 0] = 99  # outside shortlist
        shard = SimpleNamespace(org_vocab_start_index=start, num_org_vocab_padding=0)
        head = SimpleNamespace(tp_size=2, shard_indices=shard, weight=weights)

        def gather(pairs, dim):
            assert pairs.shape == (1, 4) and pairs.dtype == torch.float32
            return torch.cat([pairs, pairs.new_tensor([[7, peer, 0, 1]])], dim=dim)

        with patch.object(lp, "tensor_model_parallel_all_gather", side_effect=gather) as mock:
            ids, scores = processor.get_top_k_tokens(head, hidden, 2)
            mock.assert_called_once()
            assert ids.tolist() == [[high, peer]] and scores.tolist() == [[8, 7]]
    print("Both shortlist boundaries and packed collectives passed")


def attention():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    torch.manual_seed(331)
    cache = torch.randn((2, 32, 2304, 1, 256), device="cuda", dtype=torch.float16)
    k, v = cache.to(torch.float8_e4m3fn).view(torch.uint8).unbind()
    table = torch.arange(32, dtype=torch.int32, device="cuda")[None, :]
    for n in (8, 2048):
        q = torch.randn((n, 8, 256), device="cuda", dtype=torch.bfloat16)
        gate = torch.randn_like(q)
        indices = torch.randint(0, 32 * 2304, (n, 2052), device="cuda", dtype=torch.int32)
        indices[:, -1] = 2051
        rows = torch.zeros(n, device="cuda", dtype=torch.int32)
        results = []
        for mode in ("0", "1"):
            with patch.dict(os.environ, Q4_SM86_QSA=mode):
                config = qsa._select_config(n, 1, n > 8, 2051, True)
                if mode == "1":
                    assert config == (32, 4, 65, 32 if n == 8 else 1)
                results.append(qsa.qsa_sparse_paged_attention(
                    q, k, v, indices, table, rows, n > 8, k_scale=1., v_scale=1.,
                    output_gate=gate,
                ))
        diff = (results[0].float() - results[1].float()).abs().max().item()
        assert diff < 0.005, diff
        print(f"QSA FP8, rows={n}, max absolute difference {diff}")


def routing():
    from .routes import align
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    torch.manual_seed(331)
    samples = [torch.zeros(64), torch.arange(64) * 4, torch.arange(64) % 8,
               torch.arange(64) // 9, torch.full((64,), 255)]
    samples.extend(torch.randint(0, e, (64,)) for e in (2, 8, 32, 256) for _ in range(8))
    for dtype in (torch.int32, torch.int64):
        for sample in samples:
            ids = sample.reshape(8, 8).to(device="cuda", dtype=dtype)
            rows, experts, size = align(ids)
            expected = []
            for expert in sorted(set(sample.tolist())):
                indices = (sample == expert).nonzero().flatten().tolist()
                indices += [64] * (-len(indices) % 8)
                expected.extend((expert, indices[i:i+8]) for i in range(0, len(indices), 8))
            n = size.item()
            assert n == len(expected) * 8
            assert list(zip(experts[:n//8].tolist(), rows[:n].view(-1, 8).tolist())) == expected

    # Compare under graph replay, including the padding used by the Marlin GEMMs.
    ids = torch.rand(8, 256, device="cuda").topk(8).indices.int()
    def reference():
        return moe_align_block_size(ids, 8, 256, ignore_invalid_experts=True)
    def candidate():
        return align(ids)
    with torch.cuda.stream(torch.cuda.Stream()):
        timings = []
        for fn in (reference, candidate):
            fn()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = fn()
            graph.replay()
            torch.cuda.synchronize()
            import triton
            timings.append(1000 * triton.testing.do_bench(graph.replay, warmup=20, rep=100,
                                                          return_mode="median"))
            assert result[2].item() == ids.unique().numel() * 8
    print(f"Marlin alignment {2*len(samples)} cases, stock {timings[0]:.3f} us, "
          f"experimental {timings[1]:.3f} us")


def tree_tests(overlay):
    from .paths import verify_paths
    os.environ["Q4_SM86_LIBRARY"] = str(overlay / "libsm86.so")
    os.environ["HYBRID_TREE"] = "1"
    import wide
    wide.enabled = True
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "tree_unit.py"))
    verify_paths()
    routing()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--tree", action="store_true")
    args = parser.parse_args()
    default = Path(".build") / ("sm86-tree" if args.tree else "sm86")
    overlay = (args.overlay or default).resolve(strict=True)
    verify(overlay, tree=args.tree)
    check()
    sys.path.insert(0, str(overlay))
    rejection()
    candidates()
    attention()
    if args.tree:
        tree_tests(overlay)
