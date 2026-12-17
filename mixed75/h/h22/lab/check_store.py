"""Randomized comparison against an independent timestamp-based cache."""
import sys,os,random,collections,tempfile
from pathlib import Path
os.umask(0o077)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'v3/src'),str(root.parents[2]/'release/h25/snapshot')]
import h22_protocol as p
from types import SimpleNamespace
rng=random.Random(int(os.environ.get('STORE_SEED','784379')))
counts=collections.Counter()
with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
    path=Path(tmp)
    p.auth.KEY=path/'test.key';p.auth.KEY.write_bytes(os.urandom(32))
    st=p.Store(capacity=16)
    ref={};last={};tick=0
    for j in range(50000):
        epoch=(j//3000)
        scope=rng.choice(['project','session','project','single'])
        project=rng.choice(('a','b','c'))
        sid=str(rng.randrange(9))
        bits=rng.choice((511,1))
        cfg=dict(bits=bits,rate=.5,loss='edge',scope=scope,project=project,session=sid,generation=epoch,defer=True,ticket=str(j))
        k=(scope,project,epoch,bits)
        user=(k,sid);team=(k,None)
        tick+=1
        if scope!='single' and user in ref:
            expected='session',ref[user]
            last[user]=tick
        elif scope=='project' and team in ref:
            expected='project',ref[team]
            last[team]=tick
        else:expected='empty',None
        assert st.start(cfg)==expected
        counts[expected[0]]+=1
        n=rng.randrange(1,35)
        rest=rng.randrange(11)
        success=rng.random()>.13
        rows=int(rng.random()>.07)
        value=dict(rows=rows,tokens=n,prefix=p.sha(list(range(n))),ticket=str(j))
        ack=dict(ticket=str(j) if success else str(j-1),length=n+rest,proofs={str(n):value['prefix']})
        p.send(path,'ack',ack)
        st.pending=(path,cfg,value,j)
        keep=bool(rows and success and rest<=8 and scope!='single')
        assert st.flush()==keep and not st.flush()
        if keep:
            counts['writes']+=1
            for key in ([team,user] if scope=='project' else [user]):
                tick+=1;ref[key]=j;last[key]=tick
                while len(ref)>16:
                    oldest=min(last,key=last.get)
                    del last[oldest],ref[oldest]
                    counts['evictions']+=1
        assert len(st.items)==len(ref)<=16
print('PASS',counts)
