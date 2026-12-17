"""Read local checkpoint dtypes and count distinct FP16 values. CPU only."""
from pathlib import Path
import numpy as np
import csv,json
ROOT=Path.home()/'.local/share/ai-models'
draft=ROOT/'Qwen4-35B-A3B-Dflash2/model.safetensors'
base=ROOT/'Qwen4-35B-A3B-FP8'
target=base/json.loads((base/'model.safetensors.index.json').read_text())['weight_map']['lm_head.weight']
def header(path):
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        return json.loads(f.read(n)),n+8
def tensor(path,name):
    h,start=header(path)
    m=h[name]
    assert m['dtype']=='BF16'
    return np.memmap(path,dtype='<u2',offset=start+m['data_offsets'][0],shape=tuple(m['shape']),mode='r')
def fp16(x):
    return (x.astype('uint32')<<16).view('float32').astype('float16').view('uint16')
def analyze(name,arrays):
    n=np.zeros(32768,np.int64);rows=0
    ly=[]
    for arr in arrays:
        for i in range(0,len(arr),128):
            a=fp16(arr[i:i+128])&32767
            n+=np.bincount(a.ravel(),minlength=len(n));rows+=len(a)
            ly.append((a%8!=0).reshape(-1,128).any(axis=1).mean())
    assert n.sum()>0
    hi=n.nonzero()[0].max()
    p=n[n!=0]/n.sum()
    return dict(name=name,rows=rows,numel=n.sum(),entropy=round(float(-(p*np.log2(p)).sum()+1),3),
                abs_values=int((n>0).sum()),max=float(np.array(hi,dtype='uint16').view('float16')),
                expmax=hi>>10,subnormal=int(n[:1024].sum()-n[0]),sub_unique=int((n[:1024]>0).sum()),
                zero=n[0],odd=int(n[(np.arange(len(n))%8)!=0].sum()),above025=n[13*1024:].sum(),
                above05=n[14*1024:].sum(),above1=n[15*1024:].sum(),
                above2=n[16*1024:].sum(),odd_warp=round(float(np.mean(ly)),4))
if __name__=='__main__':
    rows=[]
    for pattern in ['fc.weight','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
                    'attention_conv.kernel_projection','mlp_conv.kernel_projection','mlp.gate_proj','mlp.up_proj','mlp.down_proj']:
        names=[name for name in header(draft)[0] if pattern in name]
        row=analyze(pattern,(tensor(draft,name) for name in names))
        rows.append(row)
        print(row,flush=True)
    order_dir=Path(__file__).resolve().parents[2]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H11-H11K-engine-1216'
    w=tensor(target,'lm_head.weight')
    for rank in [0,1]:
        ids=np.sort(np.fromfile(order_dir/f'map{rank}.bin','<i4')[:24576])+rank*124160
        row=analyze(f'head.{rank}',(w[ids[i:i+128]] for i in range(0,len(ids),128)))
        rows.append(row)
        print(row,flush=True)
    with Path(__file__).with_name('distribution.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
