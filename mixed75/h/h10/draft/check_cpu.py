"""Adapter unit tests. CPU-only stubs exercise both TP ranks without loading CUDA."""
from contextlib import redirect_stdout
from types import SimpleNamespace
import ctypes
import io
import os
from pathlib import Path
import sys
import numpy as np

stage,stock=map(Path,sys.argv[1:3])
if (stage.is_symlink() or stage.resolve().parent!=Path(__file__).parent.resolve()
        or not stage.name.startswith('.cpu-check.') or stage.resolve()==stock.resolve()):
    raise SystemExit('Run test-install.sh on the H9 directory. Only its temporary fixture is writable.')
sys.path.insert(0,str(stage))
import d3_adapter

state=SimpleNamespace(rank=0,kernel=3,other_ready=True,load=True)
all_tensors={}


class Tensor:
    def __init__(self,a,device="cuda"):
        self.a=a
        self.device=device
        self.shape=a.shape
        self.dtype=a.dtype
        all_tensors[id(self)]=self
    def data_ptr(self):return id(self)
    def is_contiguous(self):return self.a.flags.c_contiguous
    def numel(self):return self.a.size
    def index_select(self,d,x):return SimpleNamespace(data_ptr=lambda:1,shape=(24576,2048),is_contiguous=lambda:True)
    def to(self,device):self.device=device;return self
    def new_zeros(self,n):return Tensor(np.zeros(n,dtype=self.dtype))


def function(key):
    def invoke(*args):
        state.calls.append((key,args))
        if key=='d3_stage':return state.kernel
        if key=='d3_setup':
            assert ctypes.string_at(args[0],240)==(stage/'draft_fit.bin').read_bytes()
        if key=='refresh9':
            all_tensors[args[2]].a[:]=all_tensors[args[1]].a
        return 0
    return invoke


class Lib:
    def __init__(self,path):
        self.name=Path(path).name
        if not state.load and self.name=='d3_k7.so':
            raise OSError("deliberately missing")
        for key in ('d3_stage','d3_setup','propose_tree','walk_tree','reset_policy','refresh9','online7','online10'):
            setattr(self,key,function(key))


def gather(votes,local,group):
    assert local.device=="cpu" and local.a.shape==(33,) and group=='tp'
    for k in (0,1):
        votes[k].a[:]=local.a if k==state.rank or state.other_ready else 0
    state.votes+=1


def mock():
    ctypes.CDLL=Lib
    sys.modules['torch']=SimpleNamespace(half=np.float16,int32=np.int32,float32=np.float32,
        tensor=lambda x,dtype=None,device='cpu':Tensor(np.asarray(x,dtype=dtype),device),
        from_numpy=Tensor,empty_like=lambda x:Tensor(np.empty_like(x.a),x.device),
        equal=lambda x,y:np.array_equal(x.a,y.a),
        cuda=SimpleNamespace(current_stream=lambda:SimpleNamespace(cuda_stream=99),
            is_current_stream_capturing=lambda:False,
            get_device_capability=lambda device:(7,5)),
        distributed=SimpleNamespace(get_rank=lambda:state.rank,all_gather=gather))
    sys.modules['index7']=SimpleNamespace()
    sys.modules['wide']=SimpleNamespace(path=Tensor(np.zeros(8,np.int32)))
    sys.modules['vllm.distributed.parallel_state']=SimpleNamespace(
        get_tp_group=lambda:SimpleNamespace(world_size=2,cpu_group='tp'))


def run(root,rank,ready=True,enabled=True,kernel=3,load=True):
    state.calls=[]
    state.votes=0
    state.other_ready=ready
    state.kernel=kernel
    state.rank=rank
    state.load=load
    os.environ['SM75_D3']='1' if enabled else '0'
    p=root/'d7.py'
    module=dict(__file__=str(p),__name__='d7')
    exec(compile(p.read_text(),str(p),'exec'),module)
    weight=SimpleNamespace(shape=(124160,2048),device='cuda',dtype=np.float16,
        is_contiguous=lambda:True,data_ptr=lambda:9,
        index_select=lambda d,x:SimpleNamespace(data_ptr=lambda:1,shape=(24576,2048),is_contiguous=lambda:True))
    module['init'](weight,rank)
    module['init'](weight,rank)
    enabled_in_module=module.get('d3_enabled',False)
    assert state.votes==int(root==stage)
    assert module['tree'].name==('d3_k7.so' if enabled_in_module else 'tree7.so')
    snapshots=[]
    for temp,schema,which in [(0,None,'P'),(1,None,'R'),(0,{},'R'),(0,None,'P')]:
        req=SimpleNamespace(sampling_params=SimpleNamespace(temperature=temp,structured_outputs=schema),
              prefill_token_ids=list(range(65536,75000))+list(range(153000,162000)))
        module['prepare'](req)
        assert module['mode']==which
        tiles=Tensor(np.zeros((8,61,2),dtype=np.float32))
        if root==stage:
            assert module['_tiles10'] is None
            module['retain10'](tiles)
            assert (module['_tiles10'] is tiles)==(enabled_in_module and which=='P')
        pos=len(state.calls)
        module['learn'](Tensor(np.arange(8,dtype=np.int32)),Tensor(np.array([2],np.int32)))
        if which=='R':
            assert len(state.calls)==pos
        else:
            assert state.calls[-1][0]==('online10' if enabled_in_module else 'online7')
            if enabled_in_module:
                assert state.calls[-1][1][-3]==tiles.data_ptr() and module['_tiles10'] is None
                module['learn'](Tensor(np.arange(8,dtype=np.int32)),Tensor(np.array([2],np.int32)))
                assert state.calls[-1][1][-3] is None
            snapshots+=[module[k].a.copy() for k in ('chosen','present','slots','cursor')]
    return enabled_in_module,snapshots


def check():
    mock()
    for rank in [0,1]:
        _,baseline=run(stock,rank)
        for kw,active in [({},True),({'enabled':False},False),({'kernel':2},False),
                          ({'ready':False},False),({'load':False},False)]:
            actual,modified=run(stage,rank,**kw)
            assert active==actual
            assert len(modified)==len(baseline)
            for x,y in zip(baseline,modified):np.testing.assert_array_equal(x,y)
        p=stage/'draft_fit.bin'
        coeff=p.read_bytes()
        try:
            p.write_bytes(coeff[:-1])
            assert not run(stage,rank)[0]
            p.write_bytes(bytes([coeff[0]^1])+coeff[1:])
            assert not run(stage,rank)[0]
            p.unlink()
            assert not run(stage,rank)[0]
        finally:
            p.write_bytes(coeff)
    # No sampler arguments or activation decisions are changed in the stock R path.
    s=(stage/'d7.py').read_text()
    old=(stock/'d7.py').read_text()
    assert s[s.index("    mode='L'"):s.index('    print(\'H10 D3 active')]==old[old.index("    mode='L'"):old.index('    print(\'H9 active')]
    assert s[s.index('    rc=online.online7('):]==old[old.index('    rc=online.online7('):]
    assert (stage/'reduce75.py').read_text().split(' if m==8 and n==124160')[0]==(stock/'reduce75.py').read_text().split(' return o\n')[0]

if __name__=='__main__':
    stream=io.StringIO()
    with redirect_stdout(stream):check()
    logs=stream.getvalue()
    for rank in (0,1):
        assert f"H10 D3 init {rank} stage 3 fit 89dc8bfe0aef4b19" in logs
        assert f"H10 D3 active L {rank}" in logs
        assert f"H9 active R {rank}" in logs
        assert f"H9 active L {rank}" in logs
    print("Both simulated TP ranks passed. Stock L slot maps, R routing, stage 3 tile lifetime, disabled and failed activation paths verified on CPU.")
