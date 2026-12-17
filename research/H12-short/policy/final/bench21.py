"""Isolated H12 vocabulary rotation test. Requires the owner gate. No model server."""
from pathlib import Path
import os,sys,subprocess
sys.dont_write_bytecode=True
HERE=Path(__file__).parent.resolve()
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
assert Path.cwd().name=='tp2-H11-tests-engine-1216','use isolated owner gate'
ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
from fixtures21 import *
import ctypes as C,time,csv,json
from types import SimpleNamespace
MATH=HERE.parents[1]/'draftmath'
sys.path[:0]=[str(MATH/'p13'),str(MATH/'alias14'),str(MATH)]
import torch,distribution as dist,stage13,p13,alias14
import torch.nn.functional as F
def run():
    assert 'POLICY20 PASS' in (OLD/'bench.log').read_text()
    assert 'CPU21 PASS' in (HERE/'selftest.log').read_text()
    assert torch.cuda.device_count()==2
    for ln in (HERE/'sources.sha256').read_text().splitlines():
        digest,name=ln.split()
        assert sha((HERE/name).read_bytes())==digest,name
    check_p13(patch(reference()))
    torch.set_num_threads(1)
    ptr=C.c_void_p
    refresh=C.CDLL(str(ORIG/'refresh9.so')).refresh9
    refresh.argtypes=[ptr]*5
    refresh.restype=C.c_int
    lib=C.CDLL(str(OLD/'tree20.so'))
    lib.online10.argtypes=[ptr,ptr,C.c_int]+[ptr]*9
    lib.reset_policy.argtypes=[ptr]
    lib.config10.argtypes=[C.c_int,C.c_int,ptr]
    lib.config12.argtypes=[C.c_int];lib.config13.argtypes=[C.c_int]
    fit=np.fromfile(ORIG/'draft_fit.bin','<f4')
    assert fit.shape==(60,)
    prompts=synthetic_inputs()
    records=[]
    def exercise(rank,backend):
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            s=stream.cuda_stream
            torch.cuda.manual_seed(61430+rank)
            raw=static_order(rank);bank=lex.bank21(rank,raw)
            head=np.asarray(dist.tensor(dist.target,'lm_head.weight')[rank*124160:(rank+1)*124160])
            full=torch.empty((124160,2048),dtype=torch.float16,device='cuda')
            for j in range(0,len(head),2048):
                sub=dist.fp16(head[j:j+2048])
                full[j:j+len(sub)].copy_(torch.from_numpy(sub).view(torch.float16))
            assert full.is_contiguous()
            d=SimpleNamespace(N=24576,method=-1,head_weight=None,mode='P',updating=True)
            wp=torch.arange(8,dtype=torch.int32,device='cuda')
            def init0(w,r):
                if d.head_weight is None:
                    d.head_weight=w;d.chosen=torch.from_numpy(np.sort(raw[:24576])).cuda()
                    d.slim=w.index_select(0,d.chosen)
            def prepare0(req):
                arr,slots=req
                nxt=torch.from_numpy(arr).cuda()
                sm=np.zeros(124160,np.uint8);sm[arr]=1
                d.present=torch.from_numpy(sm).cuda()
                d.slots=torch.from_numpy(slots).cuda()
                d.cursor=torch.zeros(1,dtype=torch.int32,device='cuda')
                assert not refresh(full.data_ptr(),nxt.data_ptr(),d.chosen.data_ptr(),d.slim.data_ptr(),s)
            def learn0(toks,count):
                tiles=d.tiles.data_ptr() if d.tiles is not None else None
                assert not lib.online10(toks.data_ptr(),count.data_ptr(),rank*124160,full.data_ptr(),
                       d.slim.data_ptr(),d.chosen.data_ptr(),d.slots.data_ptr(),d.present.data_ptr(),
                       d.cursor.data_ptr(),tiles,wp.data_ptr(),s)
            d.init=init0;d.prepare=prepare0;d.learn=learn0
            d.bind=lambda x,w,r:F.linear(x,d.slim)
            d.finish=lambda:None
            if backend=='p13':
                dyn=stage13.DynamicHead(d,stage13.DEFAULT['head'])
                dyn.enable()
            else:
                dyn=alias14.install(d,9)
            d.init(full,rank)
            hx=torch.randn(7,2048,dtype=torch.float16,device='cuda')
            d.prepare(lex.prepare21(raw,rank,prompts['mix']))
            for _ in range(5):d.bind(hx,full,rank);F.linear(hx,d.slim)
            stream.synchronize()
            assert not lib.reset_policy(s)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                actual=d.bind(hx,full,rank)
            stream.synchronize()
            controls={};seen=set();restored=False
            for index,(code,key,effective) in enumerate(scenarios()):
                prompt=prompts[key]
                order,route=lex.decode21(bank,code,prompt)
                assert route.active==effective and route.base==code%100
                arr,slots=lex.prepare21(order,rank,prompt)
                aa,bb=by_mode(rank,code,prompt,effective)
                assert np.array_equal(arr,aa) and np.array_equal(slots,bb)
                assert not lib.reset_policy(s)
                assert not lib.config10(3,0,fit.ctypes.data)
                assert not lib.config12(route.base)
                assert not lib.config13(1)
                stream.synchronize()
                start=time.perf_counter_ns()
                d.prepare((arr,slots))
                stream.synchronize()
                us=(time.perf_counter_ns()-start)/1000.
                expected=arr.copy()
                def verify(phase):
                    nonlocal restored
                    assert np.array_equal(expected,d.chosen.cpu().numpy())
                    assert np.array_equal(expected[slots],dyn.previous.cpu().numpy())
                    active=np.zeros(124160,np.uint8);active[expected]=1
                    assert int(active.sum())==24576 and np.array_equal(active,d.present.cpu().numpy())
                    # Compare all 50,331,648 selected weight values, including touched rows.
                    matrix=full.index_select(0,d.chosen)
                    decompressed=alias14.decompress(dyn.packed,dyn.flags,dyn.offsets) if backend=='alias9' else d.slim
                    same=torch.equal(matrix.view(torch.int16),decompressed.view(torch.int16))
                    assert same,(rank,code,phase,'slim')
                    reference=F.linear(hx,matrix)
                    graph.replay()
                    bad=int((actual.view(torch.int16)!=reference.view(torch.int16)).sum().item())
                    assert not bad,(rank,code,phase,bad)
                    if phase=='fresh':
                        k=(key,effective)
                        digest=sha(actual.cpu().numpy().tobytes())
                        if k in controls:
                            assert controls[k]==digest
                            if code==38 and index:restored=True
                        controls[k]=digest
                    records.append(dict(backend=backend,rank=rank,step=index,code=code,effective=effective,phase=phase,
                                        changed_rows=int((expected!=arr).sum()),matrix=int(matrix.numel()),
                                        logits=int(reference.numel()),bitdiff=bad,setup_us=round(us,2) if phase=='fresh' else 0))
                verify('fresh')
                # Use seven previously inactive, locally legal IDs. Feed one additional
                # synthetic tile winner to the existing online10 alternative exchange.
                missing=raw[~np.isin(raw,arr)]
                chosen=missing[:7]
                win=int(chosen[-1]);alt=int(next(t for t in missing[7:] if t//2048!=win//2048))
                tiles=np.full((8,61,2),-1,np.float32)
                tiles[6,win//2048]=[8,win];tiles[6,alt//2048]=[7,alt]
                d.tiles=torch.from_numpy(tiles).cuda()
                toks=np.zeros(8,np.int32);toks[:7]=chosen+rank*124160
                d.learn(torch.from_numpy(toks).cuda(),torch.tensor([7],dtype=torch.int32,device='cuda'))
                expected[slots[:7]]=chosen;expected[slots[480]]=alt
                assert int(d.cursor.item())==7
                verify('online')
                # Confirm the tentative ID and exchange the old protected value.
                d.tiles=None
                toks[0]=alt+rank*124160
                d.learn(torch.from_numpy(toks).cuda(),torch.tensor([1],dtype=torch.int32,device='cuda'))
                expected[slots[480]]=expected[slots[7]];expected[slots[7]]=alt
                assert int(d.cursor.item())==8
                verify('promoted')
                seen.add(effective)
                d.finish()
                assert torch.equal(d.slim.view(torch.int16),full.index_select(0,d.chosen).view(torch.int16))
                print('lex21',backend,rank,code,effective,'ok',flush=True)
            assert seen=={0,1,2} and restored
            assert not lib.reset_policy(s)
            stream.synchronize()
    for rank in [0,1]:
        for backend in ('alias9','p13'):exercise(rank,backend)
    with (HERE/'gpu.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
    proof={'source':sha((HERE/'sources.sha256').read_bytes()),'result':sha((HERE/'gpu.csv').read_bytes()),
           'patch':check_p13(patch(reference())),'old':sha(reference().encode()),'tree20':sha((OLD/'tree20.so').read_bytes())}
    path=HERE/'verified.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(proof,indent=2));tmp.replace(path)
    print('POLICY21 PASS',len(records),'arrays, zero mismatches',flush=True)
if __name__=='__main__':run()
