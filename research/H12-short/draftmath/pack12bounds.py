"""CPU measurement of reversible 12-bit coverage under tile exponent offsets."""
from pathlib import Path
import distribution as d
import numpy as np,csv
def summarize(label,arrays):
    stats={}
    for h in arrays:
        for i in range(0,len(h),64):
            v=d.fp16(h[i:i+64]).view(np.float16)
            m=((v.astype(np.float32)*8).astype(np.float16).view(np.uint16)&32767)>>3
            for n in (32,64,128,256,512,1024,2048):
                if m.shape[1]%n:continue
                q=m.reshape(-1,n)
                hi=q.max(1);lo=q.min(1)
                a=stats.setdefault(n,np.zeros(5,dtype='int64'))
                a+=np.array([len(q),(hi>=2048).sum(),((hi>>7)-(lo>>7)>=16).sum(),
                             (hi-lo>=2048).sum(),(lo==0).sum()],dtype='int64')
    for n,(total,a,b,c,z) in stats.items():
        yield dict(label=label,tile=n,total=total,overflow=a,exp_span_overflow=b,mag_span_overflow=c,zero=z)
if __name__=='__main__':
    rows=[]
    for phrase in ('gate_proj','down_proj','self_attn.o_proj','attention_conv.kernel_projection'):
        names=[n for n in d.header(d.draft)[0] if phrase in n]
        rows.extend(summarize(phrase,(d.tensor(d.draft,n) for n in names)))
    w=d.tensor(d.target,'lm_head.weight')
    rows.extend(summarize('head',(w,)))
    with Path(__file__).with_name('pack12bounds.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
