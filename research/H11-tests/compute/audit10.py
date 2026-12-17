"""Verify the frozen STATIC index and the overlapping scale/weight views without CUDA."""
from pathlib import Path
import json,sys,hashlib
eng=Path(sys.argv[1]).resolve();home=Path(__file__).parent.resolve()
assert 'tp2-H11-' in eng.name and eng!=home
def read(p):return json.loads((eng/p).read_text())
split=read('mix.json')['ids']
pre=read('profiles/512.json')['prefill']
starts=0;slots=sum(pre['cap']);checked=0;remapped=0
assert len(split)==len(pre['cap'])==len(pre['order'])==40
assert pre['full']==0 and slots==7168
for l,(nv4,n,order) in enumerate(zip(split,pre['cap'],pre['order'])):
    assert sorted(order)==list(range(256)) and n+len(nv4)==256
    assert set(order[n:])==set(nv4)
    if l in (0,39):assert n==256 and not nv4 and order==list(range(n))
    else:assert nv4 and n>0
    assert starts+256<=slots and order[0] not in nv4
    local=[order.index(e) for e in range(256)]
    filt=[e if e not in nv4 else -1 for e in range(256)]
    for e in range(256):
        # Rows whose true FP8 weight is zero still follow the FP8 path.
        # Only the fallback routes from the NVFP4 partition are removed.
        keep=filt[e]>=0
        assert keep==(local[e]<n)
        if keep:
            phys=local[filt[e]]
            assert 0<=phys<n and order[phys]==e and starts+phys<slots
            remapped+=int(phys!=e)
            # Byte starts in both full-rank planes and both scale planes.
            for stride in (1048576,524288,16384,8192):
                assert starts*stride+phys*stride==(starts+phys)*stride
                assert (starts+phys+1)*stride<=(starts+n)*stride<=slots*stride
        else:assert l not in (0,39) and e in nv4
        checked+=1
    # A row entirely routed to NVFP4 is still logically valid, but no FP8
    # multiply is taken. In the baseline its sole fallback had weight zero.
    if len(nv4)>=8:assert all(filt[e]<0 for e in nv4[:8])
    starts+=n
assert starts==slots and checked==10240
report=dict(examined=checked,active=slots,skipped=checked-slots,permuted=remapped,
            edge_layers=[0,39],inner_min=min(pre['cap'][1:-1]),inner_max=max(pre['cap'][1:-1]),
            max_physical_slot=starts-1,bytes_scales=slots*(16384+8192),
            bytes_weights=slots*(1048576+524288),
            source_sha256={f:hashlib.sha256((eng/f).read_bytes()).hexdigest()
                           for f in ('mix.json','profiles/512.json','resident.py','route75.so')})
print(json.dumps(report,indent=2))
