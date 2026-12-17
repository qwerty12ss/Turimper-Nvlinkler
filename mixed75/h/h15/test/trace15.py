"""Profile-only observer on a private, already primed TP2 worker."""
def instrument(p, root, limit=4096):
    import torch
    import k7_routes as routes
    import numpy as np
    assert routes.collector is None and p.meta.shape == (40,8192) and p.meta.dtype == torch.uint8
    assert routes.current.shape == (40,8,8)
    states = torch.empty((limit+1,*p.meta.shape), dtype=p.meta.dtype, pin_memory=True)
    records = torch.empty((limit,*routes.current.shape), dtype=torch.int32, pin_memory=True)
    old = routes.end
    steps = 0
    seeded = False
    def track(padded, full, real):
        nonlocal steps, seeded
        was_prefill = p.hot.live
        live = routes.tag is not None
        result = old(padded,full,real)
        if live and not p.hot.live:
            if was_prefill:
                assert not seeded
                seeded = True
            else:
                assert seeded and steps < limit
                records[steps].copy_(routes.current,non_blocking=True)
                steps += 1
            states[steps].copy_(p.meta,non_blocking=True)
        return result
    routes.end = track
    def close():
        routes.end = old
        torch.cuda.synchronize()
        assert seeded and steps
        # The first 256 int32 values of Table are signed expert -> physical slot.
        resident = states[:steps+1].view(torch.int32)[:,:,:256].numpy() >= 0
        np.savez(root/f'windows{p.rank}.npz',logical=records[:steps].numpy(),
                 resident=np.packbits(resident,axis=-1))
        print('H15 window capture',p.rank,steps,flush=True)
    return close
