"""CPU-only integration fixture. Execute the exact new d7.py prepare and setup functions."""
from fixtures21 import *
from types import SimpleNamespace as NS, ModuleType
import ctypes as C,time,sys,contextlib,io,json,statistics,csv
class Root:
    def __init__(self,path):self.p=path
    def __truediv__(self,key):
        if key=='draft_fit.bin':return ORIG/key
        return self.p/key
class DeviceValue:
    def __init__(self,data=None,shape=None,dtype=None):
        self.data=data;self.shape=shape if shape is not None else data.shape
        self.dtype=dtype or data.dtype
        self.device='mock'
    def data_ptr(self):return self.data.ctypes.data if self.data is not None else 0
    def is_contiguous(self):return True
    def numel(self):return int(np.prod(self.shape))
    def to(self,d):return self
    def new_zeros(self,k):return DeviceValue(np.zeros(k,np.int32))
class FakeDist:
    def __init__(self,rank):self.r=rank;self.other=None
    def get_rank(self):return self.r
    def all_gather(self,outs,vote,group):
        self.vote=vote.copy()
        outs[self.r]=vote.copy()
        outs[1-self.r]=vote.copy() if self.other is None else self.other.copy()
def env21(root,rank):
    dist=FakeDist(rank)
    mock=NS(int32=np.dtype('i4'),distributed=dist,
        cuda=NS(current_stream=lambda:NS(cuda_stream=0),is_current_stream_capturing=lambda:False),
        tensor=lambda x,dtype=None,device=None:np.array(x,dtype=dtype) if device=='cpu' else DeviceValue(np.asarray(x)),
        from_numpy=DeviceValue,equal=np.array_equal,empty_like=np.empty_like)
    vals={}
    def refresh9(w,nxt,chosen,slim,stream):
        values=(C.c_int32*24576).from_address(nxt)
        vals['arr']=np.ctypeslib.as_array(values).copy()
        return 0
    def cfg10(stage,diag,ptr):
        assert stage==3 and diag==0
        vals.update(base=None,prefix=False)
        return 0
    def cfg12(x):vals['base']=x;return 0
    def cfg13(x):assert x==1;return 0
    def prefill(ptr,n,arm,stream):
        assert vals['base']==arm and 48<=arm<=71 and n==512
        vals['prefix']=True;return 0
    def reset(stream):vals['reset']=True;return 0
    tree=NS(config10=cfg10,config12=cfg12,config13=cfg13,prefill_policy19=prefill,reset_policy=reset)
    order=static_order(rank)
    ctx=dict(torch=mock,tree=tree,json=json,C=C,np=np,P=C.c_void_p,lexicon21=lex,Path=Path,order=order,
             bank21=lex.bank21(rank,order),head_weight=DeviceValue(shape=(124160,2048),dtype='fp16'),
             chosen=DeviceValue(np.empty(24576,np.int32)),method=-1,N=24576,root=Root(root),
             refresh=NS(refresh9=refresh9),slim=DeviceValue(shape=(24576,2048),dtype='fp16'))
    module=ast.parse(patch(reference()))
    module.body=[f for f in module.body if isinstance(f,ast.FunctionDef) and f.name in ('prepare','setup10')]
    exec(compile(module,'trial-source','exec'),ctx)
    return ctx,vals,dist
def exercise():
    m=ModuleType('vllm.distributed.parallel_state')
    m.get_tp_group=lambda:NS(cpu_group=1)
    sys.modules[m.__name__]=m
    prompts=synthetic_inputs()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        for key,value in [('option13',1),('draft_diag',0),('draft_mode',3),('active7.json',json.dumps({'path':'/dev/shm','mode':'L'}))]:
            (root/key).write_text(str(value))
        ranks=[env21(root,r) for r in (0,1)]
        logs=[]
        def execute(rank,code,key,expected,fail=False):
            ctx,vals,dist=ranks[rank]
            (root/'policy12').write_text(str(code))
            vals.clear()
            capture=io.StringIO()
            try:
                with contextlib.redirect_stdout(capture):ctx['prepare'](NS(prefill_token_ids=prompts[key],sampling_params=NS(temperature=0,structured_outputs=None)))
            except RuntimeError as err:
                if not fail or str(err)!='H12 inconsistent policy switch':raise
                return
            assert not fail,'accepted inconsistent policy'
            assert vals['reset'] and vals['base']==code%100 and vals['prefix']==(code%100>=48)
            result=capture.getvalue()
            assert f'H12 tree {code} rank {rank} option13 1' in result
            assert f'H12 lex {code} rank {rank} base {code%100} requested {code//100} active {expected}' in result
            assert ('H12 prefix history' in result)==(code%100>=48)
            a,b=lex.prepare21(ctx['bank21'][1][expected],rank,prompts[key])
            assert np.array_equal(a,vals['arr'])
            assert np.array_equal(b,ctx['slots'].data)
            assert ctx['present'].data.sum()==24576 and ctx['present'].data[a].all()
            assert not ctx['cursor'].data[0]
            logs.append((rank,code,expected))
        for code,key,eff in scenarios()+[(0,'light',0),(100,'light',1),(337,'empty',0)]:
            execute(0,code,key,eff)
            ranks[1][2].other=ranks[0][2].vote
            execute(1,code,key,eff)
            assert np.array_equal(ranks[0][2].vote,ranks[1][2].vote)
            ranks[1][2].other=None
        for code in (-1,72,172,272,372,400,'bad','',10**50):execute(0,code,'mix',0,True)
        execute(0,338,'mix',1)
        ranks[1][2].other=ranks[0][2].vote
        execute(1,238,'mix',2,True)
        execute(1,338,'light',2,True)
        execute(1,338,'cyr',1,True)
        execute(1,338,'mix',1)
        print('prepare+vote',len(logs),'dispatches, 12 invalid/mismatched cases rejected')
def timing():
    samples=[];summary=[]
    trial=synthetic_inputs()
    for rank in [0,1]:
        raw=static_order(rank);bank=lex.bank21(rank,raw)
        prompt=trial['mix'].tolist()
        for rep in range(160):
            for i in range(4):
                mode=(i+rep)%4
                start=time.perf_counter_ns()
                ids=np.asarray(prompt[-16384:],dtype=np.int64)
                ready=time.perf_counter_ns()
                x,switch=lex.decode21(bank,mode*100+38,ids)
                mid=time.perf_counter_ns()
                arr,slots=lex.prepare21(x,rank,ids)
                end=time.perf_counter_ns()
                if rep<10:continue
                samples.append(dict(rank=rank,mode=mode,rep=rep,select_us=(mid-ready)/1000,total_us=(end-start)/1000))
        for mode in range(4):
            q=[x for x in samples if x['rank']==rank and x['mode']==mode]
            def median(col):return round(statistics.median(x[col] for x in q),2)
            summary.append(dict(rank=rank,mode=mode,n=len(q),select_median_us=median('select_us'),prep_median_us=median('total_us')))
    for name,lst in (('timing.csv',samples),('cost.csv',summary)):
        with open(HERE/name,'w') as f:
            writer=csv.DictWriter(f,fieldnames=lst[0]);writer.writeheader();writer.writerows(lst)
    for x in summary:print(x)
if __name__=='__main__':
    check_p13(patch(reference()))
    exact_checks();exercise();timing()
    print('CPU21 PASS')
