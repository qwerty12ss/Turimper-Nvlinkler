"""Count actual distinct FP16 values for a reversible vocabulary projection."""
import torch,json
from pathlib import Path
from safetensors import safe_open
root=Path.home()/'.local/share/ai-models/NemoChonk-Nano-95B-A7B-Preview'
idx=json.loads((root/'consolidated.safetensors.index.json').read_text())['weight_map']
for tag in ['output.weight','layers.0.attention.wq.weight','layers.1.ffn.ffn.w1.weight','layers.5.shared_experts.w1.weight','layers.64.shared_experts.w2.weight']:
    if tag not in idx:continue
    with safe_open(str(root/idx[tag]),framework='pt',device='cpu') as src:
        x=src.get_tensor(tag)
        hist=torch.zeros(65536,dtype=torch.long)
        for t in x.split(1024):
            h=(t.half().view(torch.int16).flatten().long()&65535)
            hist+=torch.bincount(h,minlength=65536)
        counts=hist.sort(descending=True).values
        print(tag,x.shape,int((hist>0).sum()),int((hist[:32768]+hist[32768:]).ne(0).sum()),int(hist.view(-1,8)[:,1:].sum()),'esc',[(n,round(float(counts[n:].sum()/x.numel()),7)) for n in (1024,2048,3072,4096)],flush=True)
        if tag=="output.weight":
            p=hist[:32768]+hist[32768:]
            print('by exponent',p.view(32,1024).sum(-1).tolist(),(p.view(32,1024)>0).sum(-1).tolist(),flush=True)
