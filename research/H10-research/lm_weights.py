"""CPU-only audit of a potential lossless split-plane target LM head. Writes only aggregates."""
from pathlib import Path
import numpy as np, os, struct, json, csv
root=Path(os.environ['MODEL'])
name='lm_head.weight'
file=root/json.loads((root/'model.safetensors.index.json').read_text())['weight_map'][name]
with file.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]
    meta=json.loads(f.read(n))[name]
assert meta['dtype']=='BF16' and meta['shape']==[248320,2048]
raw=np.memmap(file,dtype='<u2',mode='r',offset=8+n+meta['data_offsets'][0],shape=tuple(meta['shape']))
with np.errstate(over='ignore',invalid='ignore'):
    lut=(np.arange(65536,dtype=np.uint32)<<16).view('<f4').astype('<f2').view('<u2')
def parts(rank):
    for i in range(rank*124160,(rank+1)*124160,512):
        yield lut[raw[i:min(i+512,(rank+1)*124160)]]
rows=[]
for rank in [0,1]:
    hist=np.zeros(32768,np.int64)
    for x in parts(rank):
        hist+=np.bincount((x&32767).ravel(),minlength=len(hist))
    vals=np.flatnonzero(hist).astype('<u2')
    assert len(vals)<=2048 and vals[-1]<31744
    inv=np.zeros(32768,np.uint16)
    inv[vals]=np.arange(len(vals))
    vals16=vals.view('<f2').astype('d')
    breaks=np.arange(0,len(vals),16)
    cnt=hist[vals]
    # The first plane holds 7-bit group plus exact sign. Second plane has 4-bit offset.
    means=(np.add.reduceat(vals16*cnt,breaks)/np.add.reduceat(cnt,breaks)).astype('<f2').astype('d')
    tables={}
    for shift in (3,2):
        cuts=np.arange(0,len(vals),1<<shift)
        tables[shift]=(np.add.reduceat(vals16*cnt,cuts)/np.add.reduceat(cnt,cuts)).astype('<f2').astype('d')
    ratios={q:[] for q in ['int8_row','int4_row','groups16','groups8','groups4','hi_byte']}
    zero_rows=0
    for bits in parts(rank):
        idx=inv[bits&32767]
        high=((idx>>4)|((bits>>8)&128)).astype('u1')
        low=((idx[:,::2]&15)|((idx[:,1::2]&15)<<4)).astype('u1')
        unpacked=np.empty_like(idx)
        unpacked[:,::2]=low&15;unpacked[:,1::2]=low>>4
        recovered=vals[(high.astype('<u2')&127)*16+unpacked] | ((high.astype('<u2')&128)<<8)
        assert np.array_equal(recovered,bits)
        X=np.abs(bits.view('<f2').astype('d'))
        norm=np.linalg.norm(X,axis=1)
        zero_rows+=(norm==0).sum()
        def add(key,z):
            ratios[key].append((np.linalg.norm(X-z,axis=1)/np.where(norm==0,1,norm))[norm!=0])
        add('groups16',means[high&127])
        for shift,table in tables.items():
            add('groups'+str(1<<shift),table[idx>>shift])
            restored=vals[((idx>>shift)<<shift)|(idx&((1<<shift)-1))] | (bits&0x8000)
            assert np.array_equal(restored,bits)
        add('hi_byte', ((bits&0x7f00)|128).view('<f2').astype('d'))
        for m,key in [(127,'int8_row'),(7,'int4_row')]:
            scale=np.max(X,axis=1,keepdims=True)/m
            add(key,scale*np.rint(X/np.where(scale==0,1,scale)))
    for key,chunks in ratios.items():
        v=np.concatenate(chunks)
        row=dict(rank=rank,method=key,magnitudes=len(vals),values=hist.sum(),rows=len(v),zeros=zero_rows,split_bitdiff=0)
        row.update({'rel_l2_p'+str(x):round(float(np.percentile(v,x)),8) for x in (10,50,90,95,99,100)})
        print(row,flush=True)
        rows.append(row)
with open('lm_weights.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
