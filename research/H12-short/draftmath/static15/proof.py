"""CPU proof for reversible 128-word groups. Zero FP32 arithmetic except exact binary shifts."""
import numpy as np
from pathlib import Path
import sys,csv
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import distribution as d
def source(label,i,rank):
    def draft(part):
        return d.tensor(d.draft,f'layers.{i}.{part}.weight')
    def half(a,axis=0):
        return np.split(a,2,axis=axis)[rank]
    if label=='qkv':
        a=np.concatenate([half(draft('self_attn.'+letter+'_proj')) for letter in 'qkv'])
    elif label=='o':a=half(draft('self_attn.o_proj'),1)
    elif label=='gate_up':
        a=np.concatenate([half(draft('mlp.'+part+'_proj')) for part in ('gate','up')])
    elif label=='down':a=half(draft('mlp.down_proj'),1)
    elif label=='fc':a=d.tensor(d.draft,'fc.weight')
    else:raise ValueError(label)
    return a
def prove(a):
    total=bad=side=zero=small=scale11=0
    for ix in range(0,len(a),128):
        orig=d.fp16(a[ix:ix+128]).reshape(-1,128)
        scaled=(orig.view(np.float16).astype(np.float32)*8).astype(np.float16).view(np.uint16)
        assert not np.any(scaled&7)
        assert np.isfinite(scaled.view(np.float16)).all()
        mag=scaled&32767
        hi=mag.max(axis=1).astype(np.int32)
        lo=mag.min(axis=1)
        bias=np.maximum(0,hi-0x3ff8).astype(np.uint16)
        overflow=lo<bias
        # The fast path stores 12 bits. The slow path stores the original
        # 128-word block verbatim. Check the packed 32-bit add, not scalar halves.
        code=scaled-bias[:,None]
        code[overflow]=0
        assert not (code&0x4007).any()
        base32=bias.astype(np.uint32)*np.uint32(65537)
        y=(code.view(np.uint32)+base32[:,None]).view(np.uint16)
        y[overflow]=scaled[overflow]
        assert not (y!=scaled).any()
        restored=(y.view(np.float16).astype(np.float32)*.125).astype(np.float16).view(np.uint16)
        bad+=int(np.sum(restored!=orig))
        total+=len(scaled)
        side+=int(np.sum(overflow))
        zero+=int(np.sum(bias==0))
        small+=int(np.sum((hi-lo)<=0x2ff8))
        scale11+=int(np.sum((hi-lo)<=0x1ff8))
    return dict(blocks=total,unchanged=zero,side=side,narrow_1536=small,narrow_1024=scale11,
                compared=total*128,bad=bad,bytes13=total*208,bytes12=total*194+side*256)
if __name__=='__main__':
    rows=[]
    for label in ('o','gate_up','down','fc','qkv'):
        for rank in [0,1]:
            subset=[dict(label=label,rank=rank,layer=i,**prove(source(label,i,rank)))
                    for i in range(1 if label=='fc' else 5)]
            assert sum(r['bad'] for r in subset)==0
            rows.extend(subset)
            groups=sum(r['blocks'] for r in subset)
            side=sum(r['side'] for r in subset)
            saved=sum(r['bytes13']-r['bytes12'] for r in subset)
            print(label,rank,'groups',groups,'escapes',side,'saved MiB',round(saved/2**20,3),
                  '11bit share',round(sum(r['narrow_1024'] for r in subset)/groups,3),flush=True)
    with (D/'proof.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
