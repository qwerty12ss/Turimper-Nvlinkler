from pathlib import Path
import tempfile,secrets,sys,os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path[:0]=[str(Path(__file__).parent/'src'),os.environ['E']]
from types import SimpleNamespace as NS
import h22_protocol as p
with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='proof22-') as name:
    root=Path(name)
    p.auth.KEY=root/'temp.key';p.auth.KEY.write_bytes(secrets.token_bytes(32))
    ids=list(range(50))
    b=p.Store()
    for cut in range(12):
        t=NS(nonce=secrets.token_hex(16),generation=0,project='alpha',session='first')
        p.offer(root,t,56,defer=True)
        cfg=p.fetch(root,t.nonce)
        proof=p.accept(root,ids,'stop')
        assert proof['queued']
        r=dict(ticket=t.nonce,rows=3,prefix=p.sha(ids[:50-cut]),tokens=50-cut,source='empty',packets=1,publishes=0,skips=0,ms=[],rms={})
        ack=p.read(root,'ack')
        assert p.authorize(cfg,r,ack)==(cut<=8)
        assert not p.authorize(cfg,{**r,'ticket':'bad'},ack)
        assert not p.authorize(cfg,{**r,'prefix':p.sha([0])},ack)
        assert not p.authorize(cfg,{**r,'tokens':51},ack)
        assert not p.authorize(cfg,r,None)
        b.pending=(root,cfg,r,{'version':cut})
        assert b.flush()==(cut<=8)
        try:p.accept(root,ids,'cancel')
        except ValueError:pass
        else:raise AssertionError
    print('OK stale / truncated / cancellation / wrong digest / grant identity / 0..8 delivered suffix')
