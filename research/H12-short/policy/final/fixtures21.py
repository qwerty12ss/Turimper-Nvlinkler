from patch21 import *
import lexicon21 as lex
import numpy as np
from pathlib import Path
import tempfile
def static_order(rank):
    return np.fromfile(ORIG/f'map{rank}.bin','<i4')
def synthetic_inputs():
    label=np.fromfile(HERE/'lexicon21.u8',np.uint8)
    c=np.flatnonzero(label==1).astype(np.int32)
    l=np.flatnonzero(label==2).astype(np.int32)
    blanks=np.full(512,0,np.int32)
    assert label[0]!=1 and label[0]!=2
    tail=np.concatenate([np.arange(10000,24000,3,dtype=np.int32),np.arange(177000,220000,7,dtype=np.int32)])
    def prompt(a,b):
        x=blanks.copy()
        x[:a]=c[-a:] if a else []
        x[a:a+b]=l[-b:] if b else []
        return np.concatenate([tail,x])
    return {'mix':prompt(64,78),'light':prompt(10,38),'latin':prompt(0,170),'empty':blanks,'cyr':prompt(180,12)}
def scenarios():
    return [(38,'mix',0),(138,'mix',1),(238,'mix',2),
            (338,'mix',1),(338,'light',2),(338,'latin',0),
            (371,'cyr',1),(71,'cyr',0),(38,'mix',0)]
def old_map(raw,rank,prompt):
    toks=np.asarray(prompt[-16384:],dtype=np.int64)-rank*124160
    toks=toks[(toks>=0)&(toks<124160)]
    mask=np.zeros(124160,dtype=bool)
    mask[raw]=True
    mask[raw[:24576-4096]]=False
    actual=toks[mask[toks]]
    _,ix=np.unique(actual[::-1],return_index=True)
    recent=actual[::-1][np.sort(ix)[:4096]]
    mask[recent]=False
    arr=np.concatenate((raw[:24576-4096],recent,raw[mask[raw]][:4096-len(recent)])).astype(np.int32)
    tail=arr[-512:][::-1].copy()
    arr.sort()
    slots=np.searchsorted(arr,tail).astype(np.int32)
    return arr,slots
def by_mode(rank,code,prompt,active):
    raw=static_order(rank)
    flags=np.fromfile(HERE/'lexicon21.u8',np.uint8)
    if rank and active:
        count=18006 if active==1 else 12288
        # Independent stable partition by original frequency, pure Python.
        yes=0;other=0;first=[];second=[]
        for t in raw:
            if flags[t+124160]==1:
                yes+=1;front=yes<=count
            else:
                other+=1;front=other<=20480-count
            (first if front else second).append(t)
        assert len(first)==20480
        raw=np.array(first+second,dtype=np.int32)
    return old_map(raw,rank,prompt)
def exact_checks():
    prompts=synthetic_inputs()
    count=0
    for rank in [0,1]:
        raw=static_order(rank)
        reference=raw.copy()
        bank=lex.bank21(rank,raw)
        state={}
        for code,key,effective in scenarios():
            prompt=prompts[key]
            order,r=lex.decode21(bank,code,prompt)
            assert (r.active,r.requested,r.base)==(effective,code//100,code%100)
            arr,slots=lex.prepare21(order,rank,prompt)
            assert len(np.unique(arr))==24576 and len(np.unique(slots))==512
            a,b=by_mode(rank,code,prompt,effective)
            assert np.array_equal(a,arr) and np.array_equal(b,slots)
            if (effective,key) in state:
                assert state[effective,key]==(arr.tobytes(),slots.tobytes())
            state[effective,key]=arr.tobytes(),slots.tobytes()
            assert np.array_equal(raw,reference) and not raw.flags.writeable
            count+=1
        for code in (-1,72,99,172,199,272,372,399,400,700):assert lex.decode21(bank,code,[])[1]==lex.BAD
        for base in range(72):
            for group in range(4):
                selection,r=lex.decode21(bank,base+100*group,prompts['latin'])
                assert r.base==base and r.requested==group
                if group in (0,3):assert selection is raw
                count+=1
    print('schedules',count,'passed')
if __name__=='__main__':exact_checks()
