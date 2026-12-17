"""CPU checks for dispatch, overlap and the shadow comparison on the exact module."""
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import torch

SRC = Path(__file__).resolve().parents[1] / 'src'


class Tail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.group = types.SimpleNamespace(world_size=2, cpu_group=object())
        cls.op = types.SimpleNamespace(_TOPK_WORKSPACE_BYTES=1<<20, qsa_select_paged_prefill=object())
        cls.modules = {
            'vllm.distributed.parallel_state': types.SimpleNamespace(get_tp_group=lambda:cls.group),
            'vllm.models.qwen4_exp.nvidia.ops': types.SimpleNamespace(qsa_indexer=cls.op),
            'prefill75': types.SimpleNamespace(barred=False,mode=1,order=2),
            'qsa10': types.SimpleNamespace(_h11_width=49152,MODE=0),
            'select9': types.SimpleNamespace(),
            'spare75': types.SimpleNamespace(),
            'k7_routes': types.SimpleNamespace(pool=types.SimpleNamespace(_quick14=True,
                                              hot=types.SimpleNamespace(live=True)))}
        spec=importlib.util.spec_from_file_location('tailguard15',SRC/'tailguard15.py')
        cls.mod=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,cls.modules):
            spec.loader.exec_module(cls.mod)

    def test_split(self):
        for n in range(1024,2304):
            a,b=self.mod.split(n,0)
            c,d=self.mod.split(n,1)
            self.assertEqual((a,d),(0,n))
            self.assertEqual(b-a,d-c)
            self.assertEqual((b-a)%16,0)
            self.assertTrue(0<=b-c<32)
            gather=list(range(a,b))+list(range(c,d))
            self.assertEqual(gather[:b]+gather[-(n-b):],list(range(n)))

    def test_restore(self):
        prior=self.op.qsa_select_paged_prefill
        close=self.mod.install(False)
        self.assertIsNot(self.op.qsa_select_paged_prefill,prior)
        close()
        self.assertIs(self.op.qsa_select_paged_prefill,prior)

    def simulate(self,n,rank,shadow=False,bad=False,refuse=False,length=524288):
        q=torch.empty((n,4,128),dtype=torch.float16)
        k=torch.empty((1,576,1,128),dtype=q.dtype)
        t=torch.zeros((1,245),dtype=torch.int32)
        v=torch.arange(n,dtype=torch.int32)
        loc=torch.tensor([0,n],dtype=v.dtype)
        out=torch.full((n,512),-1,dtype=v.dtype)
        ref=v[:,None].expand_as(out)
        logs=[]
        def original(*a,**kw):
            logs.append('H14')
            out.copy_(ref)
        def vote(both,local,group):
            both[0].copy_(local)
            both[1].copy_(local)
            if refuse:both[1][0]=0
        def select(q,k,t,v,s,o,m,order):
            self.assertEqual(len(q)%16,0)
            self.assertEqual(order,2)
            self.assertLessEqual(s.nbytes,64<<20)
            o.copy_(v[:,None])
            return True
        def gather(local,dim):
            a,b=self.mod.split(n,rank)
            self.assertTrue(torch.equal(local,ref[a:b]))
            m=b-a
            data=torch.cat((ref[:m],ref[-m:]))
            if bad:data[m,0]=-1
            return data
        self.group.rank_in_group=rank
        self.group.all_gather=gather
        self.mod.qsa10.try_prefill=select
        self.mod.spare75.index=lambda space,top:(torch.empty(space//4),None)
        counts=[0]*4
        with patch.dict(sys.modules,self.modules), patch.dict(os.environ,HYBRID_SORT=''), \
             patch.object(torch.cuda,'is_current_stream_capturing',return_value=False), \
             patch.object(torch.cuda,'get_device_capability',return_value=(7,5)), \
             patch.object(torch.distributed,'all_gather',vote):
            self.mod.run(original,shadow,counts,q,k,t,loc,v,2048,4,n,out,length,tune_sm75=True)
        self.assertTrue(torch.equal(out,ref))
        self.assertEqual(counts[1],int(bad))
        return len(logs),counts[0]

    def test_collectives(self):
        for n in (1024,1025,1055,1195,1280,1707,1792,2048,2059,2303):
            for rank in [0,1]:
                self.assertEqual(self.simulate(n,rank),(0,1))
                self.assertEqual(self.simulate(n,rank,shadow=True,bad=True),(1,1))

    def test_fallback(self):
        for n in (1023,2304):
            self.assertEqual(self.simulate(n,0),(1,0))
        self.assertEqual(self.simulate(1195,0,refuse=True),(1,0))
        self.assertEqual(self.simulate(1195,1,length=32000),(1,0))
        with patch.object(self.mod.prefill75,'order',1):
            self.assertEqual(self.simulate(1280,1),(1,0))


if __name__=='__main__':
    unittest.main()
