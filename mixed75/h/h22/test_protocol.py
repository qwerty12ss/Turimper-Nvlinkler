"""Authenticated profile boundary, cancellation, truncated tails and stale state."""
import sys,os,time,tempfile,secrets,struct,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path[:0]=['src',os.environ['E']]
import h22_protocol as p
from types import SimpleNamespace as NS
def trial():
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='test22-') as name:
        d=Path(name)
        p.auth.KEY=d/'test.key';p.auth.KEY.write_bytes(secrets.token_bytes(32))
        val=p.Store(capacity=4)
        def grant(index,project='alpha',session='agent1',scope='project',bits=7):
            root=d/str(index);root.mkdir(mode=0o700)
            t=NS(nonce=secrets.token_hex(16),generation=0,project=project,session=session)
            p.offer(root,t,bits,scope=scope)
            c=p.fetch(root,t.nonce)
            return root,c
        ids=[48,254,15,2,7]
        def record(path,c):
            r=dict(ticket=c['ticket'],rows=3,prefix=p.sha(ids[:4]),source='empty',tokens=4,packets=1,publishes=0,skips=0,ms=[],rms={})
            p.send(path,'result',r)
            val.pending=(path,c,r,{'version':1})
        def reject(fn):
            try:fn()
            except ValueError:return
            raise AssertionError('unsafe message accepted')
        a,c=grant(0)
        reject(lambda:p.fetch(a,'0'*32))
        record(a,c)
        reject(lambda:p.accept(a,ids[:3],'stop'))
        reject(lambda:p.accept(a,[1,2,3,4],'stop'))
        reject(lambda:p.accept(a,ids,'cancel'))
        assert not val.flush() and val.start(c)[0]=='empty'
        a,c=grant(1)
        record(a,c)
        p.accept(a,ids,'tool_calls')
        assert val.flush() and val.start(c)[0]=='session'
        for change,expected in [({'session':'agent2'},'project'),({'project':'beta'},'empty'),({'scope':'single'},'empty'),({'scope':'session'},'empty'),({'generation':1},'empty'),({'bits':1},'empty'),({'loss':'hard'},'empty'),({'rate':.5},'empty')]:
            assert val.start({**c,**change})[0]==expected
        a,c=grant(2,scope='session')
        record(a,c)
        p.accept(a,ids,'stop')
        assert val.flush() and val.start(c)[0]=='session' and val.start({**c,'session':'agent2'})[0]=='empty'
        a,c=grant(3)
        f=a/'h22.grant'
        f.write_bytes(f.read_bytes().replace(b'alpha',b'bravo'))
        reject(lambda:p.fetch(a,c['ticket']))
        for i in range(4,13):
            a,c=grant(i,project=str(i))
            record(a,c);p.accept(a,ids,'stop');assert val.flush()
            assert len(val.items)<=4
        print('protocol OK')
trial()
