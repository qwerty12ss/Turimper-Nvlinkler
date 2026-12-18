"""Find a reversible representation for expert exponents."""
from pathlib import Path
import struct
import numpy as np
import json
from collections import Counter
import mmap
root=Path.home()/'.local/share/ai-models/NemoChonk-Nano-95B-A7B-Preview'
sums=Counter()
records=[]
for file in sorted(root.glob('consolidated-*.safetensors')):
    with file.open("rb") as f:
        n,=struct.unpack('<Q',f.read(8))
        offsets=json.loads(f.read(n))
        data=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        for key,o in offsets.items():
            if '.experts.' not in key or not key.endswith('_scale'):continue
            a,b=o['data_offsets']
            x=np.frombuffer(data[a+8+n:b+8+n],dtype='u1')
            hist=np.bincount(x)
            idx=np.flatnonzero(hist)
            sums.update({int(i):int(hist[i]) for i in idx})
            records.append([key,int(idx[0]),int(idx[-1]),len(idx)])
        data.close()
    print(len(records),sorted(sums.items()),flush=True)
dist=Counter((y-x+1,k) for _,x,y,k in records)
print(dist)
Path('experiments/draft/scale_range.json').write_text(json.dumps(dict(count=len(records),values=sums,widths=[[a,b,n] for (a,b),n in dist.items()]),indent=2))
