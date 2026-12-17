"""Temporary exact NVFP4 scale representation. Read original files only."""
from pathlib import Path
import numpy as np,sys,json
base=Path.home()/'.local/share/ai-models/qwen4-sm75-w2d-packs'
dst=Path(sys.argv[1])
assert dst.resolve()==dst and dst.parent==Path('/dev/shm') and dst.name.startswith('tp2h11-')
for rank in [0,1]:
    meta=json.loads((base/f'packed30-{rank}.json').read_text())
    payload=np.memmap(base/f'pack30-{rank}',mode='r',dtype='u1')
    data=bytearray();index={}
    for layer,parts in meta.items():
        n=parts[0][-1][0];offset=len(data)
        offsets=np.zeros((n,2,2),dtype='<u4')
        data.extend(bytes((offsets.nbytes+127)//128*128))
        for op,j in enumerate((1,4)):
            start,size,dtype,shape=parts[j]
            rows=payload[start:start+size].reshape(n,-1)
            assert dtype=='float8_e4m3fn' and rows.shape[1]==(65536>>op)
            for i,raw in enumerate(rows):
                sums=np.cumsum(np.r_[0,np.bincount(raw,minlength=256)])
                b=int((sums[15:]-sums[:-15]).argmax())
                diff=(raw-b).astype('u1')
                np.minimum(diff,15,out=diff)
                lit=raw[diff==15]
                packed=diff[::2]|(diff[1::2]<<4)
                nlit=(diff.reshape(-1,32)==15).sum(1,dtype='i4')
                pos=nlit.cumsum()-nlit
                assert pos.max()<=65535
                anchor=pos[::8].astype('<u2')
                delta=(pos.reshape(-1,8)-anchor[:,None]).astype('u1')
                offsets[i,op]=len(data)-offset,b
                data.extend(packed.tobytes()+anchor.tobytes()+delta.tobytes()+lit.tobytes())
                data.extend(bytes((-len(data))%128))
        data[offset:offset+offsets.nbytes]=offsets.tobytes()
        index[layer]=[offset,len(data)-offset]
    (dst/f'scales-{rank}.bin').write_bytes(data)
    (dst/f'scales-{rank}.json').write_text(json.dumps(index))
    print(rank,len(data),round((301989888-len(data))/2**20,4),'MiB saved excluding scratch')
