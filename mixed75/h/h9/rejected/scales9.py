"""Exact SM75 decode-only FP8 table. Keep prefill tensors and the cache ABI intact."""
import numpy as np
import torch
from pathlib import Path
import json
tables={}
def compact(pool):
    here=Path(__file__).parent
    mode=(here/'scale9').read_text().strip()
    assert not tables
    rows=[]
    for layer in range(40):
        for name,cols in [('w13_weight_scale',512),('w2_weight_scale',2048)]:
            host=pool.scales[layer,name]
            assert host.is_contiguous() and host.dtype==torch.float16
            assert host.shape==(256,2048//128 if cols==512 else 2,cols)
            raw=host.numpy().view(np.uint16).reshape(256,-1,128)
            narrow=raw[:,:,:1]
            errors=int(np.count_nonzero(narrow!=raw))
            assert errors==0,(pool.rank,layer,name,errors)
            half=narrow.copy().view(np.float16).reshape(256,-1)
            assert np.isfinite(half).all()
            scaled=(half.astype(np.float32)*256).astype(np.float16)
            assert np.isfinite(scaled).all()
            if 0<layer<39:
                gpu=pool.banks[layer][name]
                key=gpu.data_ptr()
                assert key not in tables
                tables[key]=torch.from_numpy(half if mode=='multiply' else scaled).cuda().contiguous()
            rows.append(dict(layer=layer,key=name,n=raw.size,errors=errors,compact=half.nbytes))
    assert len(tables)==76
    (pool.root/('scales9-%d.json'%pool.rank)).write_text(json.dumps(rows,indent=2))
    print('H9 checked',pool.rank,mode,sum(x['n'] for x in rows),'scales',sum(t.nbytes for t in tables.values()),'decode bytes',flush=True)
