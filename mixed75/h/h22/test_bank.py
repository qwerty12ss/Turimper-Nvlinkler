"""Regression with real H19 store, mock just the worker return value."""
import os,sys,secrets,tempfile
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path[:0]=['src',os.environ['E']]
from h22_bank import Bank
import session14 as auth,transfer18 as wire
with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='test22-') as name:
    wire.BASE=Path(name)
    auth.KEY=wire.BASE/'lab.key'
    auth.KEY.write_bytes(secrets.token_bytes(32))
    key=secrets.token_bytes(32)
    b=Bank(key,'SP')
    def start(bank=b,user='usr',proj='proj',sid='first'):
        return bank.begin(user,proj,sid,'test-auth','test-salt')
    def close(t,bank=b):
        bank.finish(t,'error')
        return (t.d2.project,t.d2.session)
    t=start()
    wire.fetch=lambda *a:wire.VECTOR.pack(*[.1]*128)
    b.finish(t,'stop')
    before=t.d2.project,t.d2.session
    u=start()
    assert u.generation!=t.generation and u.d2.generation==t.d2.generation and close(u)==before
    p,s=close(start(sid='agent2'))
    assert p==before[0] and s!=before[1]
    assert close(start(user='someone'))[0]!=p and close(start(proj='another'))[0]!=p
    k=Bank(key,'SP')
    assert close(start(k),k)[0]!=p
    k.close()
    b.reset('usr','proj')
    assert close(start())[0]!=p
    b.close()
    print('H19 rolling generation, D2 reuse, cross-session, isolation, reset OK')
