"""Small independent checks on the full-width post-commit reader, including divergence."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import kl

class Compare(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.a=np.zeros((4,248320),dtype=np.float16)
        self.ids=[1,234567,1357,4001]
        for i,j in enumerate(self.ids):
            self.a[i,j]=12
        self.write('ref',self.a,self.ids)

    def write(self,tag,logits,ids):
        p=self.root/tag
        p.mkdir()
        (p/'ids.json').write_text(json.dumps(ids))
        np.save(p/'first.npy',logits[0])
        for r,v in enumerate(np.split(logits[1:],2,axis=1)):
            v.tofile(p/f'{r}.raw')
            (p/f'{r}.lengths').write_bytes(bytes([2,1]))

    def evaluate(self,b,ids):
        self.write('candidate',b,ids)
        return kl.compare('ref','candidate',folder=self.root)

    def test_exact(self):
        r=self.evaluate(self.a,self.ids)
        self.assertEqual((r['same_bits'],r['positions'],r['mean'],r['bad_argmax']),(4,4,0.,0))

    def test_other_rank_changed_with_identical_winner(self):
        b=self.a.copy()
        b[1,self.ids[1]]=10
        r=self.evaluate(b,self.ids)
        p,q=[np.exp(z[1].astype(float)) for z in (self.a,b)]
        p/=p.sum()
        q/=q.sum()
        self.assertAlmostEqual(r['mean'],np.sum(p*np.log(p/q))/4,places=12)
        self.assertGreater(r['mean'],0)
        self.assertEqual((r['same_bits'],r['changed_ids'],r['changed_logits']),(3,0,1))

    def test_truncate_after_difference(self):
        b=self.a.copy()
        b[1,2]=14
        r=self.evaluate(b,[1,2,7,9])
        self.assertEqual((r['common'],r['positions'],r['changed_ids'],r['bad_argmax']),(1,2,1,0))
        self.assertGreater(r['mean'],0)

    def test_missing_position(self):
        b=self.a.copy()
        self.write('bad',b,self.ids)
        (self.root/'bad/1.lengths').write_bytes(bytes([1,1]))
        with self.assertRaises(AssertionError):
            kl.compare('ref','bad',folder=self.root)

    def test_invalid_floating_point(self):
        b=self.a.copy()
        b[0,3]=float('nan')
        with self.assertRaises(AssertionError):
            self.evaluate(b,self.ids)

if __name__=='__main__':
    unittest.main()
