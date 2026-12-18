"""Both GPU top-k paths must see keys beyond 256K and honor each row's causal end."""

import torch
from batch.group import library, call
from batch.index import MAXIMUM
from engine import native


def check():
    assert native().max_positions() == MAXIMUM == 524288
    torch.manual_seed(512)
    for d in (0, 1):
        with torch.cuda.device(d):
            count = 0
            rank = library("rank")
            par = library("parallel")
            for n in (2051, 262143, 262144, 262145, 262147, 393217, 524287, 524288):
                stride = (n + 7) // 8 * 8
                for rows in (1, 3):
                    first = n - rows
                    pos = torch.tensor([first], dtype=torch.int32, device=d)
                    tmp = torch.empty(
                        (rows, par.batch_parallel_bytes()), dtype=torch.uint8, device=d
                    )
                    x = torch.randn((rows, stride), device=d)
                    a = torch.empty((rows, 2048), dtype=torch.int32, device=d)
                    b = torch.empty_like(a)
                    for case in range(4):
                        if case == 1:
                            x.round_()
                        if case == 2:
                            x.zero_()
                        if case == 3:
                            x.zero_()
                            x[:, -2056:] = 1.0
                            x[:, first:] = 2.0
                        a.fill_(-1)
                        b.fill_(-1)
                        call(rank.batch_select, rows, first, stride, x, a)
                        call(par.batch_parallel, rows, stride, x, pos, b, tmp)
                        for j in range(rows):
                            ref = (
                                x[j, : first + j + 1]
                                .argsort(descending=True, stable=True)[:2048]
                                .sort()
                                .values
                            )
                            assert torch.equal(a[j], ref) and torch.equal(b[j], ref), (
                                d,
                                n,
                                case,
                                j,
                            )
                            count += 1
            print("512K exact top-k on GPU", d, "causal rows", count, flush=True)


if __name__ == "__main__":
    check()
