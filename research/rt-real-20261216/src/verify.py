import csv, sys, pathlib as pl
import hashlib
def rows(s):return list(csv.DictReader(open('data/'+s+'.csv')))
assert len(rows('requests'))==6
for v in rows('requests'):
 assert all(v[a]=='True' for a in ('ids_H19','text_H19','repeat','answer_ok')) and not int(v['mismatch'])
for name,size,cols in [('gt',30,('diff_12_vs_19','first_differences','repeat_differences')),('multi6-check',450,('mask_diff','score_diff','miss')),('k8-check',30,('mask_diff','score_diff','miss'))]:
 t=rows(name);assert len(t)==size
 for v in t:assert all(not int(v[c]) for c in cols)
assert len(rows('multi6'))==8910 and len(rows('k8'))==3150
assert len(rows('bounds'))==3300 and len(rows('oracle'))==1100
assert sum(int(r['ball_global']) for r in rows('bounds'))==0
assert sum(int(r['key_local']) for r in rows('bounds'))==4
assert sum(int(r['key_global']) for r in rows('bounds'))==29
for n in ('gt','k8','multi6'):
 assert 'advanced running' in pl.Path('data/reserve-'+n+'.log').read_text()
if len(sys.argv)>1:print('tables OK');sys.exit(0)
from stats import root, np
with open('data/score64.csv','w') as stream:
 w=csv.writer(stream);w.writerow(['k','layer','windows','n_f32','max_abs_from_FP64','mean_abs_from_FP64'])
 for k in (128,256,512):
  N=k*256
  for l in range(10):
   d=dict(np.load(f'private/{k}-{l}.npz'))
   r=rows(f'capture{k}')[l]
   for name,h in [('K','K_sha256'),('q','Q_sha256')]:assert hashlib.sha256(d[name]).hexdigest()==r[h]
   wc=int(d['cold'])
   assert all(d[name][:wc].tobytes()==d[name][wc:].tobytes() for name in ('q','extra','tail'))
   K=d['K'].astype('d')
   z=np.memmap(root/f'{k}-{l}.f32',mode='r',dtype='f').reshape(-1,8,N+64)[:wc,:,:N]
   err=0;total=0
   for i in range(wc):
    assert d['extra'][i,:16].tobytes()==d['K'][-16:].tobytes()
    a=d['q'][i].astype('d').reshape(32,128)@K.T
    np.maximum(a,0,out=a);e=np.abs(a.reshape(8,4,N).sum(1)-z[i])
    err=max(err,e.max());total+=e.sum()
   assert err<.002
   w.writerow([k,4*l+3,wc,z.size,err,total/z.size]);stream.flush()
  print(k,flush=True)
