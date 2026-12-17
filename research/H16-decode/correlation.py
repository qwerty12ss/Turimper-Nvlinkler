from targets import *
import json
ref=list(csv.DictReader(open(h/'h15/data/short.csv')))
rows=[]
def demean(a):
    return a-a.mean(0)-a.mean(1)[:,None]+a.mean()
for file in sorted(raw.glob('links14*-001-fox-18-tp*-*.tsv')):
    tag,ext=file.stem.split('-tp')
    rank=int(ext[0])
    r=next(r for r in ref if r['tag']==tag)
    k=r['k']
    d=Path(f'results/t16{k}/results.jsonl')
    cold,hot=map(json.loads,d.read_text().splitlines())
    assert all(v['id_hash']==r['id_hash'] and v['text_hash']==r['text_hash'] and float(v['accepted'])==float(r['accepted']) and v['answer_ok'] for v in (cold,hot))
    m=np.load(raw/hot['tag']/f'r{rank}.npz')
    for v in [hot,cold]:
        for rr in (0,1):
            other=np.load(raw/v['tag']/f'r{rr}.npz')
            assert all(np.array_equal(m[key],other[key]) for key in m.files)
    a=m['experts'][:,1:39].reshape(-1,38,64)
    fp8=1+(np.diff(np.sort(a,axis=2),axis=2)!=0).sum(axis=2)
    tb={int(x['id']):x['kernel'] for x in csv.DictReader(file.read_text().splitlines()[1:],delimiter='\t')}
    e=np.loadtxt(file.with_suffix('.events'),dtype='i8')
    e=e[np.argsort(e[:,1],kind='stable')]
    def get(symbol):
        return e[np.isin(e[:,0],[i for i,nm in tb.items() if symbol in nm]),1:]
    b=get('sm75tree5build')[:,1]
    assert len(b)-1==len(fp8)
    def duration(symbol):
        a=get(symbol);a=a[(a[:,0]>=b[0])&(a[:,1]<=b[-1])]
        assert np.all(np.searchsorted(b,a[:,0]).reshape(-1,38)==np.arange(1,len(b))[:,None])
        return a.reshape(-1,38,2)/1e3
    w1=duration('merge13');w2=duration('grouped2')
    for cat,d in [('W13',w1[:,:,1]-w1[:,:,0]),('W2',w2[:,:,1]-w2[:,:,0]),('pair',w2[:,:,1]-w1[:,:,0])]:
        x=demean(fp8[1:]);y=demean(d[1:])
        assert x.shape==y.shape
        def corr(lag):
            return round(np.corrcoef(np.roll(x,lag,0).ravel(),y.ravel())[0,1],5)
        rows.append(dict(tag=tag,k=k,rank=rank,family=cat,layer_windows=x.size,mean_fp8=round(fp8[1:].mean(),5),mean_us=round(d[1:].mean(),5),slope_us=round((x*y).sum()/(x*x).sum(),5),rho=corr(0),lag_minus=corr(-1),lag_plus=corr(1)))
save('correlation.csv',rows)
for fam in ['W13','W2','pair']:
    for kk in ['128','256','512']:
        g=[x for x in rows if x['family']==fam and x['k']==kk]
        print(kk,fam,*[round(np.mean([x[u] for x in g]),4) for u in ['mean_fp8','mean_us','slope_us','rho','lag_minus','lag_plus']])
