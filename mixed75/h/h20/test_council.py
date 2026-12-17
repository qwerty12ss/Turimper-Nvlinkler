"""Portable integration tests, no model files, router or GPU."""
import sys, unittest, tempfile, struct, secrets
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import council as c, bank18 as b, transfer18 as w, session14 as auth
from unittest.mock import patch

def state(n,step):
    x=list(c.POOL.unpack(c.initial(n)))
    x[1:4]=[step,1,1]
    x[40]=step/50
    x[56]=10
    x[72:76]=[.5,0,0,step]
    return c.POOL.pack(*x)

def ring(n):
    buf=bytearray(c.SIZE)
    end=0
    for j,k in enumerate([8,1,5,4]):
        off=c.RECORD*((j+2)%4)
        struct.pack_into('<ii',buf,off,end,k)
        for i in range(k+1):
            start=off+8+i*c.POOL.size
            buf[start:start+c.POOL.size]=state(n,end+i) if end+i else c.initial(n)
        end+=k
    return bytes(buf)

class CouncilTest(unittest.TestCase):
    def setUp(self):
        self.key=secrets.token_bytes(32)
        for mod in (auth,w):
            ctx=patch.object(mod,'read_key',return_value=self.key)
            ctx.start();self.addCleanup(ctx.stop)
    def open(self,n,folder=None):
        obj=b.Bank(self.key,'SP',folder,experts=n)
        self.addCleanup(obj.close)
        return obj
    def begin(self,obj,s='s',p='p',u='u'):
        t=obj.begin(u,p,s,'auth','salt','id')
        self.addCleanup(w.discard,t.nonce)
        return t
    def finish(self,obj,t,delivered=10,n=8):
        for r in (0,1):self.assertTrue(w.publish(t.nonce,r,ring(n)))
        return obj.finish(t,'tool_calls',delivered=delivered)
    def test_seed(self):
        for n in c.SIZES:
            self.assertTrue(c.valid(c.initial(n),n))
            self.assertFalse(c.valid(c.initial(n),n+1))
        for n in (1,3,33,64):
            with self.assertRaises(ValueError):self.open(n)
    def test_bounds_and_anchor(self):
        for j,v in [(3,4),(1,-1),(4,.001),(56,-.1),(35,1),(40,3.01),(60,float('nan')),(72,8),(73,96),(1155,1)]:
            x=list(c.POOL.unpack(c.initial(4)));x[j]=v
            self.assertFalse(c.valid(c.POOL.pack(*x)),(j,v))
    def test_prefix(self):
        for n in c.SIZES:
            data=ring(n)
            self.assertEqual(c.select(data,1),c.initial(n))
            for d in range(2,20):self.assertEqual(c.select(data,d),state(n,d-1))
            for d in (0,True,None,20):
                with self.assertRaises(ValueError):c.select(data,d)
    def test_namespaces_restart_and_project(self):
        with tempfile.TemporaryDirectory() as folder:
            obj=self.open(8,folder)
            self.assertEqual(self.finish(obj,self.begin(obj)),state(8,9))
            obj.close()
            obj=self.open(8,folder)
            self.assertEqual(self.begin(obj).initial,state(8,9))
            t=self.begin(obj,'b')
            self.assertEqual(t.source,'project')
            self.assertEqual(t.initial,c.transfer(state(8,9)))
            self.finish(obj,t,12)
            self.assertEqual(self.begin(obj,'c').initial,c.transfer(c.transfer(state(8,9),state(8,11))))
            for t in (self.begin(obj,u='other'),self.begin(obj,p='other'),self.begin(self.open(4,folder)),self.begin(self.open(0,folder))):
                self.assertEqual(t.source,'empty')
    def test_rank_disagreement(self):
        obj=self.open(8)
        t=self.begin(obj)
        for r in (0,1):w.publish(t.nonce,r,ring(8<<r))
        with self.assertRaises(ValueError):obj.finish(t,'stop',delivered=2)
        self.assertEqual(self.begin(obj).source,'empty')
    def test_abort(self):
        obj=self.open(8)
        t=self.begin(obj)
        for r in (0,1):w.publish(t.nonce,r,ring(8))
        self.assertIsNone(obj.finish(t,'cancelled',delivered=8))
        self.assertEqual(self.begin(obj).source,'empty')
    def test_wrong_pool(self):
        obj=self.open(8)
        with self.assertRaises(ValueError):self.finish(obj,self.begin(obj),n=4)
        self.assertEqual(self.begin(obj).source,'empty')
    def test_stale(self):
        obj=self.open(8)
        t=self.begin(obj)
        obj.reset('u','p')
        with self.assertRaises(ValueError):self.finish(obj,t)
        self.assertEqual(self.begin(obj).source,'empty')
if __name__=='__main__':unittest.main(verbosity=2)
