"""Never imports CUDA or torch. Optionally builds D3 on a temporary CPU stage."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import install as i
import p7

def checksums(root):
    return {f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
            for f in root.rglob("*") if f.is_file()}


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected a hash error")


class Rows:
    def __init__(self, data, selection=None):
        self.data = data
        self.selection = slice(None) if selection is None else selection
    def __len__(self):
        return len(self.data[self.selection])
    def __getitem__(self, key):
        return Rows(self.data, key)
    def fill_(self, value):
        self.data[self.selection] = [value]*len(self)
    def copy_(self, src):
        assert len(self) == len(src)
        self.data[self.selection] = src.data[src.selection]


def test_cut():
    assert p7.cut(4608,16383,2,1,2048,4)==0
    for args in [(4608,16384,4,1,2048,4),(4608,16384,2,2,2048,4),
                 (4608,16384,2,1,1024,4),(4608,16384,2,1,2048,8),
                 (2304,131072,2,1,2048,4),(8,131072,2,1,2048,4)]:
        assert p7.cut(*args)==0
    for width in (16384,32768,65536,131072):
        split=p7.cut(4608,width,2,1,2048,4)
        assert split==2368
        values=list(range(4608))
        expected=[values[:split],[-1]*(2*split-4608)+values[split:]]
        for rank in (0,1):
            raw=values[:split]+[-9]*(4608-split) if not rank else [-9]*split+values[split:]
            def gather(x,dim):
                assert dim==0 and x.data[x.selection]==expected[rank]
                return Rows(expected[0]+expected[1])
            group=NS(rank_in_group=rank,all_gather=gather)
            p7.gather_rows(group,Rows(raw),split)
            assert raw==values


def test_apc(dst):
    # Execute the actual patched request hook with CPU-only scheduler doubles.
    route=(dst/i.ROUTE).read_text()
    begin=next(f for f in ast.parse(route).body if getattr(f,'name',None)=='begin')
    source=ast.get_source_segment(route,begin)
    nop=lambda *args,**kwargs:None
    called=[]
    fake=NS(zero_=nop,shape=(40,100))
    mocks=dict(wide=NS(activate=called.append,new_request=nop),
               prefill75=NS(tests=[]),mixed=NS(stats=fake),hcfast=NS(layout=nop))
    env=dict(MAP={1:1},finish=nop,collector=None,CHUNK=4608,
             borrow=NS(enter=nop),pool=NS(restore=nop,hot=NS(counts=fake,enter=nop)))
    exec(compile(source,'k7_routes.begin','exec'),env)
    with patch.dict(sys.modules,mocks):
        for size in (1,8,131072,262143,262144,262145,393216,524287,524288,128,263000,2):
            for hit in (0,size//2,max(size-1,0),size):
                req=NS(prefill_token_ids=range(size),num_computed_tokens=hit)
                env['begin'](NS(finished_req_ids=[],scheduled_new_reqs=[req]))
                assert called[-1]==('B' if size<262144 else 'S')
                assert env['expected']==size-hit
                assert env['remaining']==size-hit
                assert env['COUNT']==(size-hit+4607)//4608
    print("APC graph tests:",len(called),"including 262143/262144/262145 and long to short")


def test_merge():
    # Simulate the transport boundaries, including a peer capability veto.
    group=NS(world_size=2,rank_in_group=0,device_group='gpu',cpu_group='cpu')
    logs=[]
    alloc=lambda *a,**kw:NS(device="cuda",dtype="int64",data_ptr=lambda:2)
    tx=NS(dtype="int32",shape=(8,512),device="cuda",is_contiguous=lambda:True,data_ptr=lambda:5)
    buf=alloc()
    handle=NS(get_buffer=alloc,barrier=lambda channel:logs.append(('barrier',channel)))
    sym=NS(empty=alloc,rendezvous=lambda *a:handle)
    cuda=NS(get_device_capability=lambda:(7,5),is_current_stream_capturing=lambda:False,
            current_device=lambda:0,current_stream=lambda:NS(cuda_stream=42))
    vote=[0]
    dist=NS(_symmetric_memory=sym,ReduceOp=NS(MIN=1),all_reduce=lambda t,op,group:None)
    torch=NS(distributed=dist,cuda=cuda,device=lambda *args:"cuda",int32="int32",int64="int64",
             tensor=lambda val,**kw:NS(item=lambda:min(vote[0],val[0])))
    group.all_gather=lambda *a,**kw:'gather'
    mods={'torch':torch,'torch.distributed':dist,
          'torch.distributed._symmetric_memory':sym,
          'vllm.distributed.parallel_state':NS(get_tp_group=lambda:group),
          'shard75':NS(merge=lambda g,y:logs.append((g,y.device)))}
    def fake_kernel(a,b,c,st):
        assert st==42 and c==5
        logs.append('merge')
        return 0
    with patch.dict(sys.modules,mods),patch.object(p7,'_binding',lambda:NS(merge_p7=fake_kernel)), \
         patch.dict(os.environ,{'H10_P7_PEER':'1'}):
        p7.setup()
        assert p7._link is None
        p7.merge(group,buf,tx)
        assert logs==[("gather","cuda")]
        vote[0]=1
        p7.setup()
        for _ in range(3):p7.merge(group,p7.part(tx),tx)
        assert logs[1:]==[('barrier',0),'merge',('barrier',1)]*3
        p7._link=None
        os.environ['H10_P7_PEER']='0'
        p7.setup()
        assert p7._link is None


def test_order():
    # Independent reference, split across the H9 logical 576-key pages.
    rng=random.Random(75)
    for count in (0,1,511,512,513,575,576,577,1024,65536,131072):
        for mode in ('zeros','ties','random'):
            scores=[0 if mode=='zeros' else rng.randrange(3 if mode=='ties' else 1<<30)
                    for _ in range(count)]
            ref=sorted(sorted(range(count),key=lambda j:(-scores[j],j))[:512])
            parts=[[],[]]
            for j,score in enumerate(scores):
                parts[(j//576)%2].append((score<<32) | (0xffffffff-j))
            top=sorted([x for row in parts for x in sorted(row,reverse=True)[:512]],reverse=True)[:512]
            assert sorted(0xffffffff-(key&0xffffffff) for key in top)==ref


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--library",type=Path,default=i.HERE/"build/libp7.so")
    parser.add_argument("--d3",type=Path,help="Optional standalone D3 overlay directory")
    args=parser.parse_args()
    base=args.base.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=i.HERE) as folder:
        work=Path(folder)
        files=set(i.PREIMAGE)|{"rev2/cache_pool.py","launch.py"}
        if args.d3:
            d3=args.d3.resolve(strict=True)
            files.update(line.split()[1] for line in (d3/"h9.sha256").read_text().splitlines())
            files.update({"tree7.so","online.so","refresh9.so"})
        for n in files:
            (work/n).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(base/n,work/n)
        if args.d3:
            subprocess.run(["bash",str(d3/"install.sh"),str(work)],check=True,
                           env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
        before=checksums(work)
        i.inspect(work)
        i.install(work,args.library,dry=True)
        assert checksums(work)==before
        original=(work/i.INDEX).read_bytes()
        (work/i.INDEX).write_bytes(original+b'\n')
        expect_error(lambda:i.install(work,args.library))
        (work/i.INDEX).write_bytes(original)
        i.install(work,args.library)
        i.verify(work)
        for f,d in before.items():
            if f not in i.ORIGINALS:i.validate(work/f,d)
        installed=(work/i.RUNNER).read_bytes()
        (work/i.RUNNER).write_bytes(installed+b'\n')
        expect_error(lambda:i.verify(work,restore=True))
        (work/i.RUNNER).write_bytes(installed)
        test_apc(work)
        test_cut()
        test_merge()
        test_order()
        i.verify(work,restore=True)
        assert checksums(work)==before
        print("P7 CPU tests passed. Base", "H9+D3" if args.d3 else "H9",
              "including hash rejection, exact restore and unchanged LRU/launcher.")


if __name__=="__main__":
    main()
