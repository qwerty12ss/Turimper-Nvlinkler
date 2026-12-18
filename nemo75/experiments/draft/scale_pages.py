"""Upper bounds for a page-indexed lossless encoding of MXFP4 E8M0."""
from pathlib import Path
import struct
import numpy as np
import json,mmap
root=Path.home()/'.local/share/ai-models/NemoChonk-Nano-95B-A7B-Preview'
sums={n:np.zeros(4,dtype=np.int64) for n in (64,128,256,512,1024,2048,4096,8192,16384,49152)}
for file in sorted(root.glob('consolidated-*.safetensors')):
    with file.open("rb") as f:
        n,=struct.unpack('<Q',f.read(8))
        offsets=json.loads(f.read(n))
        data=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        for key,o in offsets.items():
            if '.experts.' not in key or not key.endswith('_scale'):continue
            a,b=o['data_offsets']
            x=np.frombuffer(data[a+8+n:b+8+n],dtype='u1').reshape(o['shape'])
            if x.shape[0]==768:x=x.reshape(768,2,-1).transpose(1,0,2).copy()
            lo=x.reshape(-1,64).min(1)
            hi=x.reshape(-1,64).max(1)
            for span,counts in sums.items():
                if span!=64:
                    stride=3 if span==49152 else 2
                    lo=lo.reshape(-1,stride).min(1)
                    hi=hi.reshape(-1,stride).max(1)
                counts+=np.bincount(np.where((lo>=120)&(hi<=121),0,np.where((lo>=119)&(hi<=122),1,np.where(lo>=111,2,3))),minlength=4)
        data.close()
    print(file,flush=True)
rows=[]
for n,s in sums.items():
    cost=np.dot([.125,.25,.5,1],s/s.sum())+4/n
    simple=np.dot([.25,.25,1,1],s/s.sum())+4/n
    print(n,(s/s.sum()).round(3),round(cost,3),round(simple,3),flush=True)
    rows.append(dict(span=n,counts=s.tolist(),ratio=cost,two_or_raw=simple))
Path('experiments/draft/scale_pages.json').write_text(json.dumps(rows,indent=2))
