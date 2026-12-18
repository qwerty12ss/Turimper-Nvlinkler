"""Decode the original E2M1 on SM75 with register permutation and row panels."""

from pathlib import Path
import json
import torch
from batch.group import library, call
from engine import pointers


def profile_panels(m):
    torch.manual_seed(971)
    lib = library("permute")
    all_codes = torch.empty((65536, 4), device=0)
    call(lib.check_expand, all_codes)
    u = (torch.arange(65536)[:, None] >> torch.arange(0, 16, 4)) & 15
    values = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    assert torch.equal(all_codes.cpu().view(torch.int32), values[u].view(torch.int32))
    result = []
    for d in (0, 1):
        with torch.cuda.device(d):
            for width in (2, 3):
                for i in (5, 34):
                    bank = m.banks[i][d]
                    hot = torch.nonzero(bank.slot >= 0).flatten()
                    ids = hot[torch.randperm(len(hot), device=d)[: width * 10]]
                    route = torch.randn((width, 788), device=d)
                    route[:, 778:].view(torch.int32).copy_(ids.view(width, 10))
                    plan = torch.zeros(181, dtype=torch.int32, device=d)
                    plan[1 : 1 + len(ids)].copy_(bank.slot[ids])
                    ptr = pointers(bank.args())
                    h = torch.empty((width * 10, 2048), device=d)
                    out = torch.empty((width * 10, 768), device=d)
                    for down in (0, 1):
                        times = []
                        dst = out if down else h
                        for mode in range(6):
                            dst.fill_(float("nan"))

                            def project():
                                call(
                                    lib.test_expert,
                                    mode,
                                    down,
                                    width * 10,
                                    ptr,
                                    route,
                                    h,
                                    out,
                                    plan,
                                )

                            project()
                            if mode == 0:
                                ref = dst.clone()
                                assert ref.isfinite().all()
                            assert torch.equal(
                                ref.view(torch.int32), dst.view(torch.int32)
                            ), (i, width, mode)
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(
                                g, stream=torch.cuda.Stream(device=d)
                            ):
                                for _ in range(10):
                                    project()
                            g.replay()
                            a = torch.cuda.Event(enable_timing=True)
                            b = torch.cuda.Event(enable_timing=True)
                            a.record()
                            for _ in range(5):
                                g.replay()
                            b.record()
                            b.synchronize()
                            times.append(round(a.elapsed_time(b) * 20, 3))
                        print("decode panel", d, width, i, down, times, flush=True)
                        result.append(
                            dict(device=d, width=width, layer=i, down=down, us=times)
                        )
                        Path(__file__).with_suffix(".json").write_text(
                            json.dumps(result, indent=2)
                        )
    return result
