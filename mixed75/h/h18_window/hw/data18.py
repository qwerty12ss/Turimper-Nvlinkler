from pathlib import Path
import numpy as np,sys,json,struct,os,csv
T=Path(os.environ['U'])
Z=Path(os.environ['Z'])
h=Path(os.environ['h'])
base=Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8'
index=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
cache={}
def wt(k):
    f=base/index[k]
    if f not in cache:
        with f.open('rb') as z:n=struct.unpack('<Q',z.read(8))[0];hdr=json.loads(z.read(n))
        cache[f]=n+8,hdr
    start,hdr=cache[f];a=hdr[k]
    assert a['dtype']=='BF16'
    return np.memmap(f,mode='r',dtype='u2',offset=start+a['data_offsets'][0],shape=tuple(a['shape']))
def save(f,rows):
    with (T/'data'/f).open('w') as w:
        x=csv.DictWriter(w,fieldnames=rows[0],lineterminator='\n');x.writeheader();x.writerows(rows)
if __name__=='__main__':
    rows=[]
    for k in sorted(index):
        if not (k.startswith('model.language_model.layers.') and k.split('.')[3] in ('0','3','12','28','33','39') or k=='lm_head.weight'):continue
        if not any(w in k for w in ('proj_qkv.','proj_z.','out_proj.','q_proj.','o_proj.','index_qk_proj.','lm_head.weight','mlp.gate.weight')):continue
        w=wt(k); vals=np.zeros(65536,np.int64);out=np.zeros(5,np.int64)
        for j in range(0,len(w),2048):
            x=(np.asarray(w[j:j+2048],dtype='u4')<<16).view('f').astype('f2')
            vals+=np.bincount(x.view('u2').ravel(),minlength=65536)
            a=(x*8).view('u2').reshape(-1,128)&32767
            out[0]+=np.count_nonzero(a.max(1)>=16384)
            out[1]+=np.count_nonzero((a.max(1)-a.min(1))>=16384)
            out[2]+=np.count_nonzero(a&7)
            out[3]+=np.count_nonzero(x.view('u2')&7)
            out[4]+=np.count_nonzero(a>=16384)
        row=dict(name=k.split('layers.')[-1],n=len(w),k=w.shape[1],unique=int((vals>0).sum()),groups=w.size//128,hi=out[0],wide=out[1],low3_scaled=out[2],low3=out[3],high=out[4])
        rows.append(row);print(*row.values(),flush=True)
    save('bounds.csv',rows)
