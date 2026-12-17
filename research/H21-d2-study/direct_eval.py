"""Direct projection evaluation and aggregate counts."""
import sys,os,csv
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,np
tmp=Path(Path('root').read_text().strip())
assert tmp.name.startswith('d2cost.') and tmp.parent==Path('/dev/shm')
def save(name,rows):
    with open('data/'+name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def read(name):return list(csv.DictReader(open('data/'+name)))
rows=[]
lag=os.getenv('DELAYED')=='1'
for d in samples(['test','hold','train']):
    if d.name=='ledger':continue
    scores=np.load(tmp/(d.name+('-stale.npy' if lag else '-direct.npy')),mmap_mode='r')
    n=int(d.mask.sum())
    assert scores.shape==(4,n,7,16,16)
    base=d.accept[:n]
    for tag,a in zip(['archive','lag32','lag128','lag512'] if lag else ['archive','direct','direct025','direct4'],scores):
        raw=d.raw.copy()
        raw[:n,112:1904]=a.reshape(n,-1).view('i')
        acc=d.replay(raw=raw)[:n,0]
        if tag=='archive':
            assert np.array_equal(acc,base)
            assert np.array_equal(raw,d.raw)
        assert np.array_equal(acc[:32],base[:32])
        for group,mask in [('all',slice(None)),('early',slice(None,n//2)),('late',slice(n//2,None))]:
            x,y=base[mask],acc[mask]
            rows.append(dict(group=d.group,name=d.name,arm=tag,split=group,windows=len(x),taken=x.sum(),new=y.sum(),delta=(y-x).sum(),improved=(y>x).sum(),worse=(y<x).sum(),gained=(y-x).clip(min=0).sum(),lost=(x-y).clip(min=0).sum(),pp=round(100*(y-x).sum()/(7*len(x)),6)))
if lag:save('lag-tree.csv',[r for r in rows if r['arm']!='archive'])
else:save('direct-tree.csv',rows)
allrows=read('tree.csv')+read('direct-tree.csv')+(read('lag-tree.csv') if lag else [])
out=[]
for tag in dict.fromkeys(r['arm'] for r in allrows):
    for name,groups in [('all',['train','test','hold']),('independent',['test','hold']),('dev',['train'])]:
        for seg in ['all','early','late']:
            sel=[r for r in allrows if r['split']==seg and r['group'] in groups and r['arm']==tag]
            row=dict(arm=tag,sample=name,segment=seg)
            for k in 'windows taken new delta improved worse gained lost'.split():
                row[k]=sum(int(r[k]) for r in sel)
            assert row['new']-row['taken']==row['delta']==row['gained']-row['lost']
            row['pp']=round(100*row['delta']/(7*row['windows']),6)
            row['rel_tokens_pct']=round(100*row['delta']/(row['windows']+row['taken']),6)
            row['max_us_at_H20']=round(13846.247*row['delta']/(row['windows']+row['taken']),3)
            row['pos']=sum(int(r['delta'])>0 for r in sel)
            row['neg']=sum(int(r['delta'])<0 for r in sel)
            out.append(row)
save('summary.csv',out)
