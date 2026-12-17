"""Only standard Python; no model, prompt archives or real authentication needed."""
import asyncio, concurrent.futures, os, secrets, tempfile, unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import session14 as mod
from segment14 import SegmentCache
import tok14

class Native:
    def __init__(self):
        self.count=0
    def tokenize_segment(self,text,allow_special=False):
        self.count+=1
        return [ord(text[0]),len(text),int(allow_special)]
    def _encode_chat_segments(self,segments):
        return [self.tokenize_segment(t) for t in segments]
    def apply_chat_template(self,conv,tools=None):
        return self._encode_chat_segments(conv)

class SessionTests(unittest.TestCase):
    def setUp(self):
        self.key=secrets.token_bytes(32)
        self.n=Native()
        self.long='ю'*3072
        self.t=1800000000
        self.c=SegmentCache(self.n)
    def sign(self,who='a',s='s',t=1800000000):
        return mod.issue(self.key,who,s,'test','salt','id',now=t)
    def scope(self,t,when=1800000000):
        return mod.verify(self.key,t,'test','salt','id',now=when)
    def test_scopes(self):
        a,b,c=(self.scope(s) for s in (self.sign(),self.sign(s='z'),self.sign(who='b')))
        self.assertEqual(len(set((a,b,c))),3)
        self.assertTrue(all([a,b,c]))
        self.assertEqual(a,self.scope(self.sign(t=self.t+1),self.t+1))
        self.assertEqual([self.c.lookup(x,self.long)[1] for x in [a,a,b,c,a,b,None]], [False,True,False,False,True,True,False])
    def test_invalid(self):
        token=self.sign()
        for proof in (None,'',token+'!',token.upper(),self.sign(t=self.t-180),self.sign(t=self.t+1)):
            self.assertIsNone(self.scope(proof))
        for args in [(self.key,token,'different','salt','id'),(self.key,token,'test','salt',''),(self.key,token,'test','x','id'),(secrets.token_bytes(32),token,'test','salt','id')]:
            self.assertIsNone(mod.verify(*args,now=self.t))
    def test_secret_permissions(self):
        with tempfile.TemporaryDirectory() as d,patch.object(mod,'KEY',Path(d)/'key'):
            self.assertIsNone(mod.read_key())
            mod.KEY.write_bytes(self.key)
            mod.KEY.chmod(0o644)
            self.assertIsNone(mod.read_key())
            mod.KEY.chmod(0o600)
            self.assertEqual(mod.read_key(),self.key)
            mod.KEY.write_bytes(b'bad')
            self.assertIsNone(mod.read_key())
    def test_limits_and_expiration(self):
        now=[0]; c=SegmentCache(self.n,clock=lambda:now[0])
        a='a'*64
        self.assertFalse(c.lookup(a,self.long)[1])
        c.limit=c.size
        c.lookup('b'*64,self.long)
        self.assertLessEqual(c.size,c.limit)
        self.assertFalse(c.lookup(a,self.long)[1])
        now[0]+=180
        self.assertFalse(c.lookup(a,self.long)[1])
        self.assertFalse(c.lookup(a,'short')[1])
        self.assertFalse(c.lookup(a,self.long,allow_special=True)[1])
        ids,_=c.lookup(a,self.long);ids[0]=1
        self.assertNotEqual(c.lookup(a,self.long)[0][0],1)
        self.assertEqual(len(c.mem),1)
    def test_renderer(self):
        tok14.cache=None
        for scope in ('a','a',None,'b','a'):
            self.assertEqual(tok14.run(self.n,Native,[self.long],None,{},scope),[[ord('ю'),3072,0]])
        self.assertEqual(self.n.count,3)
        other=Native()
        tok14.run(other,Native,[self.long],None,{},'a')
        self.assertEqual(other.count,1)
    def test_duplicate_headers(self):
        raw=SimpleNamespace(headers=SimpleNamespace(getlist=lambda _:['one','two']))
        self.assertIsNone(mod.resolve(raw,None))
    def test_concurrent(self):
        async def run():
            async def handle(name):
                with mod.rendering(name,SimpleNamespace(cache_salt='q')):
                    await asyncio.sleep(0)
                    self.assertEqual(mod.CURRENT.get(),name)
                    loop=asyncio.get_running_loop()
                    return await loop.run_in_executor(pool,self.c.lookup,mod.CURRENT.get(),self.long)
            with concurrent.futures.ThreadPoolExecutor(4) as pool,patch.object(mod,'resolve',side_effect=lambda a,_:a):
                for flag in (False,True):
                    out=await asyncio.gather(*(handle(f'{r:064x}') for r in range(32)))
                    self.assertEqual([v for _,v in out],[flag]*32)
            self.assertIsNone(mod.CURRENT.get())
        asyncio.run(run())
    def test_error_reset(self):
        with self.assertRaises(RuntimeError),patch.object(mod,'resolve',return_value='a'*64):
            with mod.rendering(None,SimpleNamespace(cache_salt=None)):
                raise RuntimeError
        self.assertIsNone(mod.CURRENT.get())

if __name__=='__main__':unittest.main()
