from decode.layout import capacities
import shutil
def reshape_banks(m,prior,avg=309,tilt=2.0):
    caps=capacities(prior,avg,tilt)
    print(caps,flush=True)
    sync()
    cache.before_prefill()
    for pair in m.banks.values():
        for b in pair:
            del b.hot
    torch.cuda.empty_cache()
    memory()
    for d in (0,1):
        block=torch.empty((sum(caps.values()),2,engine.PER_MATRIX),device=d,dtype=torch.uint8)
        pos=0
        for i,k in caps.items():
            b=m.banks[i][d]
            b.hot=block[pos:pos+k]
            b.capacity=k
            pos+=k
    m.place(prior)
    memory()
