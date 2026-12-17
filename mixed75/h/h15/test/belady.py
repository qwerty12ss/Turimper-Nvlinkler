"""Offline lower bound for a cache pinned for the entire current window."""
import csv
from collections import defaultdict,deque
from pathlib import Path
import sys


def optimum(initial, requests):
    loaded = set(initial)
    future = defaultdict(deque)
    for i, batch in enumerate(requests):
        for e in batch:
            future[e].append(i)
    misses = []
    never = len(requests)
    for i, batch in enumerate(requests):
        for e in batch:
            assert future[e].popleft() == i
        missing = batch - loaded
        misses.append(len(missing))
        if missing:
            def priority(e):
                return future[e][0] if future[e] else never
            candidates = sorted(loaded-batch, key=priority, reverse=True)
            assert len(candidates) >= len(missing)
            loaded.difference_update(candidates[:len(missing)])
            loaded.update(missing)
    return misses


def offline_test():
    from itertools import combinations, product
    U = range(4)
    req = [set(b) for k in (1,2) for b in combinations(U,k)]
    def brute(cache, rows):
        if not rows:
            return 0
        batch = rows[0]
        n = len(batch-cache)
        return n + min(brute((cache-set(out))|batch,rows[1:])
                       for out in combinations(cache-batch,n))
    for rows in product(req,repeat=4):
        initial={0,1,2}
        assert sum(optimum(initial,rows)) == brute(initial,rows)
    print('Exhaustive grouped-cache check passed')


def analyze(root, source, out):
    import json
    import numpy as np
    observed=[]
    per_window=[]
    mix=json.loads((source/'mix.json').read_text())
    for rank in [0,1]:
        layout=json.loads((source/'state'/f'layout{rank}.json').read_text())
        data=np.load(root/f'windows{rank}.npz')
        ids=data['logical'].reshape(-1,40,64)
        states=np.unpackbits(data['resident'],axis=-1).astype(bool)
        n=len(ids)
        assert len(states)==n+1 and ids.min()>=0 and ids.max()<256
        actual=np.zeros((n,40),dtype='i4')
        oracle=np.zeros_like(actual)
        for layer in range(40):
            seed=set(layout['seed'][layer])
            excluded=set(mix['ids'][layer])
            status=states[:,layer]
            assert seed==set(np.flatnonzero(status[0]))
            assert (status.sum(axis=1)==len(seed)).all()
            assert not status[:,list(excluded)].any()
            selected=np.zeros((n,256),dtype=bool)
            selected[np.arange(n)[:,None],ids[:,layer]]=True
            assert not (selected & ~status[1:]).any(), ('missing',rank,layer)
            assert not (status[1:] & ~status[:-1] & ~selected).any(), ('extra',rank,layer)
            actual[:,layer]=(selected & ~status[:-1]).sum(axis=1)
            oracle[:,layer]=optimum(seed,[set(r) for r in ids[:,layer].tolist()])
            lru=int(actual[:,layer].sum())
            best=int(oracle[:,layer].sum())
            assert best<=lru
            observed.append(dict(rank=rank,layer=layer,windows=n,capacity=len(seed),
                                 fp8=256-len(excluded),unique_access=int(selected.sum()),
                                 lru=lru,optimal=best,avoidable=lru-best,
                                 lru_windows=int(np.count_nonzero(actual[:,layer]))))
        per_window.append((actual,oracle))
        for mode, value in zip(['LRU','OPT'],[actual,oracle]):
            print(rank,mode,n,int(value.sum()),np.percentile(value.sum(1),[50,95,99,100]),
                  int(np.count_nonzero(value.sum(1))))
    print('TP2 equal misses by step',np.array_equal(per_window[0][0],per_window[1][0]))
    with out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=observed[0],lineterminator='\n')
        w.writeheader()
        w.writerows(observed)

if __name__ == '__main__':
    offline_test()
    if len(sys.argv)>1:
        analyze(*map(Path,sys.argv[1:]))
