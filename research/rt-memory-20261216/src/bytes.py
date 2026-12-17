import numpy as np,csv,hashlib
from pathlib import Path
src=Path('../qwen4-35b-sm75-tp2-20261204/performance/tp2-ncu-5-1214/control')
with open('data/weight-bytes.csv','w') as f:
 w=csv.writer(f);w.writerow(['case','rank','matrix','fmt','unique_experts','payload_bytes','entropy_b_per_byte','repeated128','repeated4096','constant128','dictionary5_ratio','dictionary6_ratio','dictionary7_ratio'])
 for tag in ('jsonedit','diffedit','last'):
  for rank in [0,1]:
   p=src/f'sample-{tag}-{rank}'
   ids,fmt,slots=[np.fromfile(p/str(x),dtype='<i4') for x in (0,2,3)]
   unique,first=np.unique(ids,return_index=True)
   for mat,typ,num,size in [('W13',8,6,1048576),('W2',8,8,524288),('W13',4,10,524288),('W2',4,13,262144)]:
    pick=slots[first[fmt[unique]<0]] if typ==8 else fmt[unique][fmt[unique]>=0]
    assert len(set(pick))==len(pick)
    a=np.memmap(p/str(num),mode='r',dtype='u1').reshape(-1,size)[pick].ravel()
    counts=np.bincount(a,minlength=256)
    probs=counts[counts>0].astype('f8')/len(a);entropy=-np.sum(probs*np.log2(probs))
    # np.unique on a fixed-width void type performs a bytewise comparison including trailing zeros.
    repeated=[len(a)//g-len(np.unique(a.view('V'+str(g)))) for g in (128,4096)]
    flat=np.sum(np.ptp(a.reshape(-1,128),axis=1)==0)
    order=np.argsort(-counts)
    ratios=[]
    for b in [5,6,7]:
     lut=np.ones(256,dtype='u1');lut[order[:(1<<b)-1]]=0
     exc=lut[a].reshape(-1,512).sum(axis=1)
     length=len(a)*b//8+len(exc)*4+int(((exc+15)//16*16).sum())+(1<<b)
     ratios.append(length/len(a))
    w.writerow([tag,rank,mat,typ,len(pick),len(a),entropy,*repeated,flat,*ratios]);f.flush()
    print(tag,rank,mat,typ,*repeated,round(entropy,2),*[round(y,3) for y in ratios])
