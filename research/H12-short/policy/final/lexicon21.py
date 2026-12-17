"""Per-request vocabulary order only. All IDs are local to the same fixed rank."""
from pathlib import Path
import numpy as np
from hashlib import sha256
N=24576
RANK=124160
FIX=N-4096
def profile21(flags,raw):
    ids=np.asarray(raw[-512:],dtype=np.int64)
    ids=ids[(ids>=0)&(ids<2*RANK)]
    x=flags[ids]
    c=int((x==1).sum())
    l=int((x==2).sum())
    if c>=6 and 2*c>=l:return 1
    if c>=4 and 6*c>=l:return 2
    return 0
def reorder21(rank,original,flags,kind):
    if rank==0 or kind==0:return original
    assert rank==1 and kind in (1,2,4,5)
    # Keep frequency within each class. Do not duplicate rows or move them between ranks.
    c=(flags[original+RANK]==1)
    if kind==1:limit=int(c.sum())
    elif kind==2:limit=min(12288,int(c.sum()))
    elif kind==4:limit=min(8192,int(c.sum()))
    else:limit=min(16384,int(c.sum()))
    # Preserve the order of the popular rows and keep the mandatory script
    # entries static, ahead of the normal 4096 per-request potential replacements.
    core=np.flatnonzero(c)[:limit]
    rem=np.flatnonzero(~c)
    core=np.sort(np.concatenate([core,rem[:FIX-len(core)]]))
    use=np.zeros(len(original),dtype=bool)
    use[core]=True
    assert len(core)==FIX
    return np.concatenate([original[use],original[~use]])
def select21(rank,original,flags,mode,raw):
    kind=profile21(flags,raw) if mode==3 else mode
    return reorder21(rank,original,flags,kind),kind
def prepare21(order,rank,prompt):
    toks=np.asarray(prompt[-16384:],dtype=np.int64)-rank*RANK
    toks=toks[(toks>=0)&(toks<RANK)]
    mask=np.zeros(RANK,dtype=bool)
    mask[order]=True
    mask[order[:FIX]]=False
    actual=toks[mask[toks]]
    _,ix=np.unique(actual[::-1],return_index=True)
    recent=actual[::-1][np.sort(ix)[:4096]]
    mask[recent]=False
    arr=np.concatenate((order[:FIX],recent,order[mask[order]][:4096-len(recent)])).astype(np.int32)
    assert len(arr)==N
    tail=arr[-512:][::-1].copy()
    arr.sort()
    assert np.all(arr[1:]>arr[:-1])
    slots=np.searchsorted(arr,tail).astype(np.int32)
    return arr,slots

# Static token classes derived only from the public tokenizer. No user text or
# requests are read when building the per-rank schedules.
from typing import NamedTuple
SHA='010d8f2bf016d4a293a9edc273c7ed693bbcaa2b86b737da458566afccd4eee2'
MAP_SHA=('c7730634c3a23a9e8b51ae7f4c6a85e552410d0da3546b8d9c011176f75a2d1e',
         'e6a7687253ce449d12c75d6e84020a8023284de7c932f435205c8c8f9fc77931')
class Switch(NamedTuple):
    encoded:int
    base:int
    requested:int
    active:int
    digest:bytes
OFF=Switch(0,0,0,0,bytes(32))
BAD=Switch(-1,-1,-1,-1,bytes(32))
def bank21(rank,original):
    if rank not in (0,1) or original.dtype!=np.int32 or sha256(original.tobytes()).hexdigest()!=MAP_SHA[rank]:
        raise RuntimeError('H12 unsupported rank or vocabulary')
    labels=Path(__file__).with_suffix('.u8').read_bytes()
    if len(labels)!=2*RANK or sha256(labels).hexdigest()!=SHA:raise RuntimeError('H12 invalid token classes')
    flags=np.frombuffer(labels,np.uint8)
    bank=(original,reorder21(rank,original,flags,1),reorder21(rank,original,flags,2))
    legal=np.sort(original)
    if not all(np.array_equal(legal,np.sort(x)) for x in bank):
        raise RuntimeError('H12 ineligible lexicon')
    for x in bank:x.flags.writeable=False
    return (flags,bank)
def decode21(bundle,encoded,raw):
    flags,bank=bundle
    if not (0<=encoded<400) or encoded%100>71:return bank[0],BAD
    group,base=divmod(encoded,100)
    if not group:return bank[0],Switch(encoded,base,0,0,bytes(32))
    ids=np.ascontiguousarray(raw[-16384:],dtype=np.int64)
    if ids.ndim!=1:return bank[0],BAD
    effective=profile21(flags,ids) if group==3 else group
    return bank[effective],Switch(encoded,base,group,effective,sha256(memoryview(ids).cast("B")).digest())
def read21(root,bundle,raw):
    try:
        code=int((root/'policy12').read_text().strip())
        return decode21(bundle,code,raw)
    except (OSError,ValueError,TypeError,AttributeError,OverflowError):
        return bundle[1][0],BAD
