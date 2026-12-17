"""Portable CPU transaction tests using a transient lab key."""
import sys,os,unittest,secrets,types,tempfile
from pathlib import Path
X=Path(__file__).parent.resolve()
sys.path[:0]=[str(X/'src'),str(X/'lab')]
import bank18 as A
import transfer18 as w
import session14 as h
key=secrets.token_bytes(32)
h.read_key=w.read_key=lambda:key
def state(num):return w.VECTOR.pack(*([num]*16+[10.]*16))
class Raw:
    def __init__(self,t):
        self.headers=types.SimpleNamespace(getlist=lambda n:[t.headers[n]] if n in t.headers else [])
class Replay(unittest.TestCase):
    def setUp(self):
        self.b=A.Bank(key,'SP')
        self.addCleanup(self.b.close)
    def start(self,a='s',p='p',u='u',b=None):
        t=(b or self.b).begin(u,p,a,'auth','salt','id')
        self.addCleanup(w.discard,t.nonce)
        return t
    def commit(self,t,z=1,b=None):
        b=b or self.b
        x=state(z);self.assertTrue(all(w.publish(t.nonce,i,x) for i in [0,1]))
        self.assertEqual(b.finish(t,'tool_calls'),x)
    def test_isolation(self):
        self.commit(self.start())
        self.assertEqual(self.start().initial,state(1))
        self.assertEqual(self.start(a='b').source,'project')
        self.assertEqual(self.start(a='b').initial,w.VECTOR.pack(*([.5]*16+[2.5]*16)))
        self.assertEqual(self.start(p='q').source,'empty')
        self.assertEqual(self.start(u='v').source,'empty')
        self.b.reset('u','p','s');self.assertEqual(self.start().source,'project')
        self.b.reset('u','p');self.assertEqual(self.start().source,'empty')
    def test_stale(self):
        a,b=self.start(),self.start()
        self.commit(a)
        with self.assertRaises(ValueError):self.commit(b,-2)
        with self.assertRaises(ValueError):self.b.finish(a,'stop')
        self.assertEqual(self.start().initial,state(1))
    def test_abort(self):
        for why in ['abort','length','error',None]:
            t=self.start()
            for i in [0,1]:w.publish(t.nonce,i,state(2))
            self.b.finish(t,why)
            self.assertEqual(self.start().source,'empty')
            self.assertFalse(w.publish(t.nonce,0,state(1)))
        t=self.start()
        with self.assertRaises(TimeoutError):self.b.finish(t,'stop',.001)
        self.assertEqual(self.start().source,'empty')
    def test_bad(self):
        t=self.start()
        self.assertFalse(w.publish(t.nonce,1,state(float('nan'))))
        self.assertFalse(w.publish(t.nonce,1,state(4)))
        w.publish(t.nonce,0,state(1));w.publish(t.nonce,1,state(2))
        with self.assertRaises(ValueError):self.b.finish(t,'stop')
        self.assertEqual(self.start().source,'empty')
    def test_binding(self):
        t=self.start()
        scope=h.verify(key,t.headers[h.HEADER],'auth','salt','id')
        req=types.SimpleNamespace(vllm_xargs={w.ARG:'bad','other':5})
        for bad in [None,'other']:
            w.forward(Raw(t),req,bad);self.assertEqual(req.vllm_xargs,{'other':5})
        w.forward(Raw(t),req,scope)
        req.extra_args=req.vllm_xargs
        self.assertEqual(w.receive(req),(t.nonce,w.ZERO))
        (w.folder(t.nonce)/'initial').write_bytes(state(2))
        self.assertEqual(w.receive(req),(None,w.ZERO))
    def test_restart_expiry(self):
        stamp=[5.]
        with tempfile.TemporaryDirectory() as f:
            b=A.Bank(key,'SP',f,clock=lambda:stamp[0],ttl=10)
            self.commit(self.start(b=b),b=b);b.close()
            b=A.Bank(key,'SP',f,clock=lambda:stamp[0],ttl=10)
            self.assertEqual(self.start(b=b).initial,state(1))
            stamp[0]+=11
            self.assertEqual(self.start(b=b).initial,w.ZERO)
            b.close()
    def test_capacity(self):
        b=A.Bank(key,'S',limit=2)
        for i in 'abc':self.commit(self.start(a=i,b=b),b=b)
        self.assertEqual(self.start(a='a',b=b).source,'empty')
        self.assertEqual(self.start(a='c',b=b).source,'session')
        b.close()
    def test_project(self):
        b=A.Bank(key,'P')
        self.commit(self.start(b=b),b=b);self.commit(self.start(a='new',b=b),-1,b=b)
        self.assertEqual(w.VECTOR.unpack(self.start(b=b).initial)[0],.25)
        b.close()
    def test_reset_inflight(self):
        ticket=self.start()
        self.b.reset('u','p')
        with self.assertRaises(ValueError):self.commit(ticket)
        self.assertEqual(self.start().source,'empty')
    def test_missing_identity(self):
        for k in ('a','u','p'):
            with self.assertRaises(ValueError):self.start(**{k:' '})
    def test_no_double_publication(self):
        t=self.start()
        self.assertTrue(w.publish(t.nonce,0,state(1)))
        self.assertFalse(w.publish(t.nonce,0,state(2)))
        self.assertTrue(w.publish(t.nonce,1,state(1)))
        self.b.finish(t,'stop')
        self.assertFalse(w.folder(t.nonce).exists())
        self.assertEqual(self.start().initial,state(1))
    def test_accumulator(self):
        b=A.Bank(key,'D')
        self.addCleanup(b.close)
        self.commit(self.start(b=b),b=b)
        x=w.VECTOR.unpack(self.start(b=b).initial)
        self.assertAlmostEqual(x[0],.8)
        self.assertEqual(x[-1],2.5)
        self.assertEqual(w.VECTOR.unpack(self.start(a='else',b=b).initial)[0],.5)
    def test_dimensions(self):
        for x in (state(1)[:-4],state(1)+b'0',w.VECTOR.pack(*(31*[0.]+[-.5])),state(float('inf'))):
            self.assertFalse(w.good(x))
    def test_mode_separation(self):
        with tempfile.TemporaryDirectory() as f:
            b=A.Bank(key,'SP',f)
            self.commit(self.start(b=b),b=b);b.close()
            for settings in (dict(mode='SP',key=secrets.token_bytes(32)),dict(mode='SP',namespace='next-version',key=key),dict(mode='S',key=key)):
                b=A.Bank(folder=f,**settings)
                self.assertEqual(self.start(b=b).source,'empty')
                b.close()
if __name__=='__main__':unittest.main(verbosity=2)
