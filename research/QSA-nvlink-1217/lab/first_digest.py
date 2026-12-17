"""Audit preserved first-logit arrays and SHA-256 manifests from the GPU run.
Remaining generated logits are verified from the original audit CSVs only.
"""
import tarfile,io,sys,hashlib
from aggregate import A,load,save
def digest():
    import numpy as np
    lookup={}
    for k in (64,128,256,512):
        for r in load(A/'data'/f'shorta{k}.csv'):
            if r['tag'].startswith('audit'):
                lookup[r['tag']]=(k,'fox',r['graph'])
    for r in load(A/'data/six.csv'):
        if r['phase']=='audit':
            key='-'.join((r['graph'],r['k'],r['task'],'audit'))
            lookup[key]=(int(r['k']),r['task'],r['graph'])
    assert len(lookup)==56
    rows=[]
    with tarfile.open(A/'private/scratch-a.tar.gz','r|gz') as f:
        for entry in f:
            if not entry.name.endswith('/first.npy'):continue
            key=entry.name.split('/')[0]
            k,t,g=lookup.pop(key)
            x=np.load(io.BytesIO(f.extractfile(entry).read()),allow_pickle=False)
            assert x.size==248320 and np.all(np.isfinite(x))
            rows.append(dict(k=k,task=t,graph=g,tag=key,dtype=str(x.dtype),elements=int(x.size),
                             sha256=hashlib.sha256(x.tobytes(order='C')).hexdigest()))
    assert not lookup
    save('first_logits',sorted(rows,key=lambda x:(x['k'],x['task'],x['tag'])))
def main():
    if '--extract' in sys.argv:digest()
    rows=load(A/'summary/first_logits.csv')
    files=load(A/'summary/audit-files-A.csv')
    assert len(rows)==56 and len(files)==64
    for r in load(A/'summary/checks.csv'):
        if r['session']!='A':continue
        g=[x for x in rows if x['k']==r['k'] and x['task']==r['job']]
        assert len(g)==int(r['checks'])
        assert len(set((x['sha256'],x['dtype']) for x in g if int(x['elements'])==248320))==1
        assert all(int(x['elements'])==248320 for x in g)
        if r['job']=='fox':
            for rank in [0,1]:
                paths=[x['tag']+f'/{rank}.raw' for x in g]
                shards=[x for x in files if x['file'] in paths]
                assert len(shards)==len(paths)==8
                assert len(set((x['sha256'],x['size']) for x in shards))==1
                assert int(shards[0]['size'])>=(int(r['generated'])-1)*124160*2
    print('OK 56 finite first arrays, 64 short-run file hashes, identical per task and length')
if __name__=='__main__':main()
