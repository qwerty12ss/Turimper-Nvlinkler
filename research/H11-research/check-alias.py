"""CPU validation of static scale offsets, without launching or editing a GPU model."""
import os,json,csv
from pathlib import Path
src=Path(os.environ['eng'])
profile=json.loads((src/'profiles/512.json').read_text())['prefill']
masks=json.loads((src/'mix.json').read_text())['ids']
result=[]
for rank in (0,1):
 plan=json.loads((src/'state'/f'layout{rank}.json').read_text())
 assert plan['cap']==profile['cap']
 seen=set()
 offset=0
 for layer,(n,row,mask) in enumerate(zip(plan['cap'],profile['order'],masks)):
    assert n+len(mask)==256 and set(row[n:])==set(mask) and plan['seed'][layer]==row[:n]
    assert sorted(row)==list(range(256)) and n>0 and offset+256<=7168
    inv={eid:i for i,eid in enumerate(row)}
    for eid in range(256):
        phys=inv[eid]
        if eid in mask:
            assert phys>=n and inv[row[0]]==0
        else:
            assert phys<n and offset+phys not in seen
            seen.add(offset+phys)
    for name,pitch in [('W13',16*512*2),('W2',2*2048*2)]:
        result.append(dict(rank=rank,layer=layer,op=name,first=offset,valid=n,unused=256-n,offset_bytes=offset*pitch,live_bytes=n*pitch,alias_bytes=(256-n)*pitch))
    offset+=n
 assert seen==set(range(7168))
 live=sum(r['live_bytes'] for r in result if r['rank']==rank)
 alias=sum(r['alias_bytes'] for r in result if r['rank']==rank)
 assert live==168*2**20 and alias==72*2**20
 print(rank,len(seen),live,alias)
with Path(__file__).with_name('scale-alias.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=result[0].keys());w.writeheader();w.writerows(result)
