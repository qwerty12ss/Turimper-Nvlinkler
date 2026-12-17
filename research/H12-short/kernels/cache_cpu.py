"""Compute LRU pre-states from archived routes. Does not import torch or initialise CUDA."""
from pathlib import Path
import numpy as np,json
HERE=Path(__file__).parent.resolve()
ROOT=HERE.parents[2]
PERF=ROOT/'reports/qwen4-35b-sm75-tp2-20261204/performance'
REF=PERF/'tp2-H11-H11K-engine-1216'
CFG=json.loads((REF/'profiles/512.json').read_text())['decode']
SLOTS=np.array(CFG['cap'],dtype='i4')
SEED=CFG['seed']
MASK=json.loads((REF/'mix.json').read_text())['ids']
FMTS=np.full((40,256),-1,dtype='i4')
DEFAULT=np.array([v[0] for v in SEED],dtype='i4')
ROUND=(SLOTS+63)//64*64
IDX=np.arange(40)
STAT=256+4*ROUND+64
assert SLOTS.sum()==6912 and all(len(v)==n for v,n in zip(SEED,SLOTS))
for i,ids in enumerate(MASK):
    assert not set(SEED[i]).intersection(ids)
    FMTS[i,ids]=np.arange(len(ids),dtype='i4')
def seed():
    meta=np.zeros((40,2048),dtype='i4')
    meta[:,:256]=-1
    for i,ids in enumerate(SEED):
        n=SLOTS[i]
        meta[i,ids]=np.arange(n)
        meta[i,256:256+n]=ids
        meta[i,STAT[i]-64+3]=n
    return meta
def step(meta,ids):
    # Unique logical ID per slot class. For NV or invalid ids, remap to first FP8 or the reserved seed.
    raw=ids.reshape(40,64)
    assert raw.min()>=0 and raw.max()<256
    logical=raw.copy()
    nv=FMTS[IDX[:,None],raw]>=0
    first=np.where(nv,256,raw).min(axis=1)
    fallback=np.where(first<256,first,DEFAULT)
    logical=np.where(nv,fallback[:,None],raw)
    need=np.zeros((40,256),bool)
    need[IDX[:,None],logical]=True
    need[[0,39]]=False
    c=STAT-64
    clock=meta[IDX,c]+1
    missing=need&(meta[:,:256]<0)
    hits=need&~missing
    l,x=np.nonzero(hits)
    meta[l,256+ROUND[l]+meta[l,x]]=clock[l]
    for layer in np.flatnonzero(missing.any(axis=1)):
        incoming=np.flatnonzero(missing[layer])
        n=SLOTS[layer];q=ROUND[layer]
        owners=meta[layer,256:256+n]
        stamps=meta[layer,256+q:256+q+n].view('u4')
        pool=np.flatnonzero(~need[layer,owners])
        victims=pool[np.lexsort((pool,stamps[pool]))[:len(incoming)]]
        assert len(victims)==len(incoming)
        old=owners[victims]
        assert (old>=0).all() and not need[layer,old].any()
        meta[layer,old]=-1
        meta[layer,incoming]=victims
        owners[victims]=incoming
        stamps[victims]=clock[layer]
        meta[layer,256+2*q:256+2*q+len(incoming)]=victims
        meta[layer,256+3*q:256+3*q+len(incoming)]=incoming
    meta[IDX[1:39],c[1:39]]=clock[1:39]
    meta[IDX,c+2]=missing.sum(1)
    meta[IDX,STAT]+=hits.sum(1).astype('i4')
    meta[IDX,STAT+2]+=missing.sum(1).astype('i4')
    mapped=meta[IDX[:,None],logical]
    assert (mapped[1:39]>=0).all()
    return missing.sum(1),mapped
def scenarios(k,n=192):
    paths=PERF/f'tp2-sm75-1213/T{k}/routes.npy'
    series=np.load(paths,mmap_mode='r')[:n].astype('i4')
    meta=seed()
    misses=[];mapping=[];states=[meta.copy()]
    for ids in series:
        m,y=step(meta,ids)
        misses.append(m);mapping.append(y);states.append(meta.copy())
    misses=np.stack(misses)
    total=misses.sum(1)
    clear=np.flatnonzero(total==0);one=np.flatnonzero(total==1)
    chosen=[0,int(clear[len(clear)//2]),int(one[len(one)//2]),1+int(np.argmax(total[1:]))]
    assert len(set(chosen))==4
    return series,np.stack(states),misses,np.stack(mapping),chosen
if __name__=='__main__':
    for k in (128,256,512):
        seq,states,m,y,chosen=scenarios(k)
        print(k,'misses',m.sum(),'layers w/miss',(m>0).sum(),'single',(m==1).sum(),'heavy',(m>1).sum(),
           'selected',[(i,int(m[i].sum())) for i in chosen],flush=True)
