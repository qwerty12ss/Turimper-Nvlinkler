"""Read-only, no execution of code from the model. Output spectral statistics only."""
import numpy as np, json, csv, hashlib
from pathlib import Path
root=Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8'
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
def load(key):
 with (root/index[key]).open('rb') as f:
  n=int.from_bytes(f.read(8),'little');h=json.loads(f.read(n))[key]
  assert h['dtype']=='BF16'
  i,j=h['data_offsets'];f.seek(8+n+i);data=f.read(j-i)
  assert len(data)==j-i
  return (np.frombuffer(data,'<u2').astype('u4')<<16).view('f4').astype('f8').reshape(h['shape']),hashlib.sha256(data).hexdigest()
def eig(m):
 e,v=np.linalg.eigh(m);e=e[::-1];p=e/e.sum()
 return p,v[:,::-1]
def share(v,m):return np.trace(v.T@m@v)/np.trace(m)
with open('data/weights.csv','w') as f:
 w=csv.writer(f);w.writerow(['layer','W_sha256','q_norm_sha256','k_norm_sha256','K_raw_pc2_pct','K_scaled_pc2_pct','K_scaled_pc8_pct','K_dims90','K_dims99','Q_mean_per_head_pc2_pct','Q_scaled_in_Kpc2_pct','K_xy_pct','K_scaled_pc2_after_rope_mix_pct'])
 layers=sorted(int(k.split('.')[3]) for k in index if k.startswith('model.language_model.layers.') and k.endswith('self_attn.indexer.index_qk_proj.weight'))
 assert len(layers)==10
 for l in layers:
  key=f'model.language_model.layers.{l}.self_attn.indexer.'
  a,ha=load(key+'index_qk_proj.weight');q,hq=load(key+'q_layernorm.weight');k,hk=load(key+'k_layernorm.weight')
  assert a.shape==(640,2048)
  m=a.reshape(5,128,-1);C=m@m.transpose(0,2,1)
  scale=1+np.stack([q]*4+[k])
  G=C*scale[:,:,None]*scale[:,None,:]
  v=G[-1];p,V=eig(v)
  top=np.mean([eig(z)[0][:2].sum() for z in G[:4]])
  qor=np.mean([share(V[:,:2],z) for z in G[:4]])
  # Hypothetical average over independent, uniform phases for the first 32 RoPE pairs.
  mixed=np.zeros_like(v);mixed[64:,64:]=v[64:,64:]
  for j in range(32):mixed[j,j]=mixed[j+32,j+32]=(v[j,j]+v[j+32,j+32])/2
  line=[100*eig(C[-1])[0][:2].sum(),100*p[:2].sum(),100*p[:8].sum(),np.searchsorted(p.cumsum(),.90)+1,np.searchsorted(p.cumsum(),.99)+1,100*top,100*qor,100*share(np.eye(128)[:,:2],v),100*eig(mixed)[0][:2].sum()]
  w.writerow([l,ha,hq,hk,*line]);print(l,*[round(x,3) for x in line]);f.flush()
