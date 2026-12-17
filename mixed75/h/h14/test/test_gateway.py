"""Check the real header resolver and async rendering scope without a running HTTP server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import secrets
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import session14 as m
from segment14 import SegmentCache


class GatewayTests(unittest.TestCase):
    def setUp(self):
        key=secrets.token_bytes(32)
        self.key=key
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file=Path(self.temp.name)/'sign'
        self.file.write_bytes(key)
        self.file.chmod(0o600)
        for obj,attr,value in ((m,'KEY',self.file),(m.time,'time',lambda:1800000000)):
            p=patch.object(obj,attr,value)
            p.start()
            self.addCleanup(p.stop)

    def signed(self,session,*,user='user',auth='auth',when=1800000000):
        proof=m.issue(self.key,user,session,auth,'salt','common',now=when)
        mapping={'authorization':[auth],m.HEADER:[proof]}
        raw=SimpleNamespace(headers=SimpleNamespace(getlist=mapping.__getitem__))
        return raw,mapping

    def render(self,raw,*,salt='salt',ident='common'):
        r=SimpleNamespace(cache_salt=salt,session_id=ident)
        with m.rendering(raw,r):
            current=m.CURRENT.get()
        self.assertIsNone(m.CURRENT.get())
        return current,r.cache_salt

    def test_namespace_refresh(self):
        a,_=self.signed('a')
        b,_=self.signed('b')
        a2,_=self.signed('a',when=1799999990)
        c,_=self.signed('a',user='other')
        d,_=self.signed('a',auth='new')
        original=self.render(a)
        self.assertTrue(original[0])
        self.assertNotEqual(original[1],'salt')
        self.assertEqual(original,self.render(a2))
        for index in (0,1):
            self.assertEqual(len({self.render(v)[index] for v in (a,b,c,d)}),4)

    def test_binding_and_key_rotation(self):
        a,h=self.signed('a')
        self.assertEqual(self.render(a,salt='other'),(None,'other'))
        self.assertEqual(self.render(a,ident='other'),(None,'salt'))
        h['authorization'].append('auth')
        self.assertEqual(self.render(a),(None,'salt'))
        h['authorization']=['other']
        self.assertEqual(self.render(a),(None,'salt'))
        h['authorization']=['auth']
        h[m.HEADER]*=2
        self.assertEqual(self.render(a),(None,'salt'))
        h[m.HEADER].pop()
        self.assertTrue(self.render(a)[0])
        self.file.write_bytes(secrets.token_bytes(32))
        self.assertEqual(self.render(a),(None,'salt'))

    def test_symlink(self):
        link=Path(self.temp.name)/'link'
        link.symlink_to(self.file)
        with patch.object(m,'KEY',link):
            self.assertIsNone(m.read_key())

    def test_racing_misses(self):
        barrier=threading.Barrier(8)
        class Slow:
            def tokenize_segment(self,text,allow_special=False):
                barrier.wait(timeout=10)
                return [7,11,14]
        c=SegmentCache(Slow())
        with ThreadPoolExecutor(8) as pool:
            jobs=[pool.submit(c.lookup,'owner','x'*2048) for _ in range(8)]
            self.assertTrue(all(f.result()==([7,11,14],False) for f in jobs))
        self.assertEqual(len(c.mem),1)
        self.assertEqual(c.size,sum(v[1] for v in c.mem.values()))
        self.assertEqual(c.lookup('owner','x'*2048),([7,11,14],True))

if __name__=='__main__':
    unittest.main()
