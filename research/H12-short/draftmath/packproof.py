"""Exhaustive proof over the BF16 input alphabet plus structural tests for P13."""
import numpy as np
from pathlib import Path
import distribution as d
import json
def pack16(r):
    assert r.dtype==np.uint16 and r.shape[-1]==16
    assert (r&7==0).all()
    p=r[...,:13].copy()
    for x in range(3):
        q=r[...,13+x]
        for j in range(4):p[...,4*x+j]|=(q>>(3*j+3))&7
        p[...,12]|=((q>>15)&1)<<x
    return p
def unpack13(p):
    assert p.dtype==np.uint16 and p.shape[-1]==13
    out=np.empty(p.shape[:-1]+(16,),dtype=p.dtype)
    out[...,:13]=p&0xfff8
    for x in range(3):
        q=out[...,13+x]
        q[...]=((p[...,12]>>x)&1)<<15
        for j in range(4):q|=(p[...,4*x+j]&7)<<(3*j+3)
    return out
def scan(name,weights):
    n=0;bad=0;high=0.;peak=0
    for w in weights:
        for i in range(0,len(w),128):
            h=d.fp16(w[i:i+128]);a=h.view(np.float16)
            peak=max(peak,int(np.max(h&32767)))
            z=(a.astype(np.float32)*8).astype(np.float16).view(np.uint16)
            n+=a.size;bad+=int((z%8!=0).sum())
    return dict(name=name,n=n,bad=bad,max=float(np.array(peak,dtype='uint16').view('float16')))
if __name__=='__main__':
    with np.errstate(over='ignore',invalid='ignore'):
        words=np.arange(65536,dtype=np.uint16)
        h=d.fp16(words);v=h.view(np.float16)
        ok=np.isfinite(v)&(np.abs(v)<=8188)
        h=h[ok];v=v[ok]
        z=(v.astype(np.float32)*8).astype(np.float16).view(np.uint16)
        assert np.all(z&7==0)
        assert np.array_equal(h,(z.view(np.float16).astype(np.float32)/8).astype(np.float16).view(np.uint16))
        rng=np.random.default_rng(16)
        raw=np.repeat(np.arange(8192,dtype=np.uint16),16)<<3
        rng.shuffle(raw)
        raw=raw.reshape(-1,16)
        assert np.array_equal(raw,unpack13(pack16(raw)))
        qwords=np.zeros((16*13,16),dtype=np.uint16)
        for i in range(qwords.shape[0]):qwords[i,i//13]=1<<(3+i%13)
        assert np.array_equal(qwords,unpack13(pack16(qwords)))
    rows=[]
    rows.append(scan('draft',(d.tensor(d.draft,n) for n,m in d.header(d.draft)[0].items() if n!='__metadata__'
                       and m['dtype']=='BF16' and len(m['shape'])==2 and n.endswith('.weight'))))
    rows.append(scan('full-head',[d.tensor(d.target,'lm_head.weight')]))
    report=dict(accepted_bf16_words=int(ok.sum()),unique_fp16_words=len(np.unique(h)),single_bit_vectors=qwords.shape[0],arrays=rows)
    print(report)
    Path(__file__).with_name('packproof.json').write_text(json.dumps(report,indent=2)+'\n')
