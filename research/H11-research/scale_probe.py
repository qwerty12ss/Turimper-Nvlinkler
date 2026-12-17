"""Read the H10 Marlin scale byte streams. Encode/decode on CPU, never modify packs."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'.local/share/ai-models/qwen4-sm75-w2d-packs'
dst=Path(__file__).parent
rows=[]
def code(raw):
    assert raw.ndim==1 and raw.size%256==0
    hist=np.bincount(raw,minlength=256)
    sums=np.cumsum(np.r_[0,hist])
    b=(sums[15:]-sums[:-15]).argmax().item()
    off=(raw-b).astype(np.uint8)
    off[off>14]=15
    lits=raw[off==15]
    pack=off[0::2]|(off[1::2]<<4)
    num=(off.reshape(-1,32)==15).sum(axis=1,dtype=np.int32)
    ptr=num.cumsum()-num
    assert (not ptr.size) or ptr.max()<=65535
    anchor=ptr[::8].astype('<u2')
    delta=(ptr.reshape(-1,8)-anchor[:,None]).astype('u1')
    rc=np.empty_like(raw)
    rc[::2]=pack&15
    rc[1::2]=pack>>4
    tmp=rc.reshape(-1,32)
    escaped=tmp==15
    pop=np.cumsum(escaped,axis=1,dtype='i4')-1
    begin=anchor.astype('i4')[:,None]+delta
    idx=(begin.reshape(-1,1)+pop)[escaped]
    rc+=b
    tmp[escaped]=lits[idx]
    assert np.array_equal(rc,raw)
    return lits.size,pack.nbytes+anchor.nbytes+delta.nbytes+lits.nbytes+1
for rank in (0,1):
    meta=json.loads((base/f'packed30-{rank}.json').read_text())
    payload=np.memmap(base/f'pack30-{rank}',dtype='u1',mode='r')
    assert len(payload)==2717947712
    for layer,parts in meta.items():
        for op,j in (('W13',1),('W2',4)):
            start,size,dtype,shape=parts[j]
            assert dtype=='float8_e4m3fn'
            x=payload[start:start+size].reshape(shape[0],-1)
            assert x.shape[1]==(65536 if j==1 else 32768)
            lit=out=aligned=0
            for scale in x:
                n,total=code(np.asarray(scale))
                lit+=n;out+=total;aligned+=((total+127)//128*128)+4
            rows.append(dict(rank=rank,layer=layer,op=op,experts=len(x),bytes=size,literals=lit,coded_bytes=out,aligned128_with_index=aligned,mismatches=0))
    for op in ('W13','W2','all'):
        items=[s for s in rows if s['rank']==rank and (op=='all' or s['op']==op)]
        a,b,c,d,e=[sum(s[k] for s in items) for k in ('experts','bytes','literals','coded_bytes','aligned128_with_index')]
        print(rank,op,a,b,c,round(100*c/b,4),d,e,round((b-e)/2**20,4),'MiB saved',flush=True)
with (dst/'scale-probe.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
