"""Optional two-process test of the actual startup vote over a CPU Gloo group."""
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from datetime import timedelta

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
here=Path(__file__).resolve().parent
os.environ["TMPDIR"]=str(here)
sys.path.insert(0,str(here/"src"))
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank,uri):
    # Exercise the actual _init_d3 function against a real group. The optional
    # library load and the GPU capability query are the only mocked operations.
    import ast
    import d3_adapter
    source=ast.parse((here/"src/d7.py").read_text())
    fn=next(x for x in source.body if isinstance(x,ast.FunctionDef) and x.name=="_init_d3")
    script=compile(ast.Module(body=[fn],type_ignores=[]),"src/d7.py","exec")
    dist.init_process_group("gloo",init_method=uri,world_size=2,rank=rank,timeout=timedelta(seconds=30))
    try:
        g=SimpleNamespace(world_size=2,cpu_group=dist.group.WORLD)
        sys.modules['vllm.distributed.parallel_state']=SimpleNamespace(get_tp_group=lambda:g)
        digest=d3_adapter.FIT_SHA256
        l=object()
        tests=[((l,digest),True),
               ((l,digest) if rank==0 else (None,'missing'),False),
               ((l,digest) if rank==1 else (None,'missing'),False),
               ((l,digest if rank==0 else 'a'*64),False),
               ((None,"off"),False)]
        for returned,ready in tests:
            stock=object()
            ns=dict(torch=torch,root=here,method=-1,tree=stock,d3_enabled=False)
            exec(script,ns)
            with patch.object(torch.cuda,'get_device_capability',return_value=(7,5)), \
                 patch.object(d3_adapter,'load',return_value=returned):
                ns['_init_d3'](SimpleNamespace(device='cpu'),rank)
            assert ns['d3_enabled'] is ready
            assert ns['tree'] is (l if ready else stock)
            assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=here) as folder:
        mp.spawn(worker,args=((Path(folder)/"group").as_uri(),),nprocs=2,join=True)
    assert not torch.cuda.is_initialized()
    print("Gloo startup vote passed for five scenarios on each TP rank. CUDA stayed uninitialized.")
