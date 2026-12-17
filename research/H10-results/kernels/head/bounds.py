"""CPU Cauchy lower vs upper bounds. The kernel rounding error margin is not certified. No oracle threshold. screening for an exact 10+2 bit code table. No activations are exported."""
from pathlib import Path
import numpy as np, struct,json,csv
base=Path(__file__).resolve().parent
tmp=Path((base.parent/'private_path').read_text().strip())
root=Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8'
name='lm_head.weight'
file=root/json.loads((root/'model.safetensors.index.json').read_text())['weight_map'][name]
with file.open('rb') as f:
 n=struct.unpack('<Q',f.read(8))[0]
 meta=json.loads(f.read(n))[name]
assert meta['dtype']=='BF16' and meta['shape']==[248320,2048]
raw=np.memmap(file,dtype='<u2',mode='r',offset=8+n+meta['data_offsets'][0],shape=tuple(meta['shape']))
with np.errstate(over='ignore',invalid='ignore'):
 lut=(np.arange(65536,dtype=np.uint32)<<16).view('<f4').astype('<f2').view('<u2')
def parts(r):
 for i in range(r*124160,(r+1)*124160,512):
    yield lut[raw[i:min(i+512,(r+1)*124160)]]
xx=[]
for k in (128,256,512):
 f=tmp/f'auditD1/{k}-core-L/hidden.raw'
 pts=np.fromfile(f,dtype='<f2').reshape(-1,8,2048)
 assert len(pts)==16
 xx.append(pts.reshape(-1,2048))
X=np.concatenate(xx,axis=0).astype('d')
norm=np.linalg.norm(X,axis=1)
assert np.isfinite(norm).all()
out=[]
for rank in (0,1):
 hist=np.zeros(32768,np.int64)
 for x in parts(rank):
    hist+=np.bincount((x&32767).ravel(),minlength=len(hist))
 vals=np.flatnonzero(hist).astype('<u2')
 assert len(vals)<=2048
 inv=np.zeros(32768,np.uint16)
 inv[vals]=np.arange(len(vals))
 cnt=hist[vals];cuts=np.arange(0,len(vals),4)
 cent=(np.add.reduceat(vals.view('<f2').astype('d')*cnt,cuts)/np.add.reduceat(cnt,cuts)).astype('<f2').astype('d')
 alltrue=[];upper=[]
 for x in parts(rank):
    W=x.view('<f2').astype('d')
    Q=cent[inv[x&32767]>>2]*np.where(x&32768,-1,1)
    est=Q@X.T
    err=np.outer(np.linalg.norm(W-Q,axis=1),norm)
    alltrue.append((est-err).max(0))
    upper.append(est+err)
 best=np.max(np.stack(alltrue),axis=0)
 U=np.concatenate(upper)
 assert np.all(U.max(0)>=best-1.e-10)
 for i,k in enumerate((128,256,512)):
    comp=(U[:,i*128:i*128+128]>=best[None,i*128:i*128+128])
    live=comp.reshape(124160,16,8).any(2)
    aligned=live.reshape(-1,16,16).any(1)
    f=live.mean();g=aligned.mean()
    row=dict(rank=rank,k=k,windows=16,single=comp.mean(),union_mean=f,union_max=live.mean(0).max(),
             tile16_mean=g,optimistic_bytes_row=(10+12*f)/16,optimistic_bytes_tile=(10+12*g)/16)
    print(row,flush=True)
    out.append(row)
with (base/'bounds.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
