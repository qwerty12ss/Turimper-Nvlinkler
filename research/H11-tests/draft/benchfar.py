"""Small CUDA Graph probe for a scheduled GPU slot: page voting, host K/V, visibility and stale-page masks."""
from pathlib import Path
import os,sys,ctypes as C,csv
def run():
    visible=os.getenv('CUDA_VISIBLE_DEVICES','')
    if visible!='3,4':
        sys.path.insert(0,str(Path('../..').resolve()))
        from run_local_probe import GPUS
        assert visible==','.join(GPUS)
    import torch,far11
    assert torch.cuda.device_count()==2
    P=C.c_void_p
    I=C.c_int
    lib=C.CDLL(str(Path(__file__).with_name('libfar11.so')))
    lib.save11.argtypes=[P]*5+[I,P]
    lib.note11.argtypes=[P,P,P]
    lib.get11.argtypes=[P]*5+[I,I,P]
    assert lib.bytes11()==(537+16384)*4
    log=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream(device=rank)):
            torch.manual_seed(431+rank)
            raw=C.c_void_p()
            host=torch.empty((8192,5,256),dtype=torch.float16,device='cpu',pin_memory=True)
            assert lib.cudaHostGetDevicePointer(C.byref(raw),C.c_void_p(host.data_ptr()),C.c_uint(0))==0
            far11.lib=lib
            state=far11.state=torch.zeros(537+16384,dtype=torch.int32,device='cuda')
            k=torch.randn((5,8192,1,128),dtype=torch.float16,device='cuda')
            v=torch.randn_like(k)
            pos=torch.arange(8192,dtype=torch.int64,device='cuda')
            bank=torch.empty((5,512,256),dtype=torch.float16,device='cuda')
            # Exact quarter-turn in NeoX pairing, no numerical tolerance needed.
            table=torch.zeros(16384,128,dtype=torch.float16,device='cuda');table[:,64:]=1.
            table[::2,:64]=1.;table[::2,64:]=0.
            seq=torch.tensor([16384],dtype=torch.int32,device='cuda')
            indices=torch.zeros(8,512,dtype=torch.int32,device='cuda')
            indices[0]=torch.randperm(512,device='cuda').int()
            q=torch.cuda.current_stream().cuda_stream
            def pipeline():
                for _ in range(10):far11.capture(indices)
                assert lib.get11(state.data_ptr(),raw,bank.data_ptr(),table.data_ptr(),seq.data_ptr(),16384,2,q)==0
            def record():
                assert lib.save11(state.data_ptr(),raw,pos.data_ptr(),k.data_ptr(),v.data_ptr(),8192,q)==0
            state[0]=1;state[1]=8192
            record();pipeline()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=torch.cuda.current_stream()):pipeline()
            for mode in [1,2,0,1]:
                state.zero_();state[0]=mode;state[1]=8192
                g.replay()
                # Previous host pages do not become visible across requests.
                assert state[536].item()==0
                state[2]=0
                record()
                g.replay()
                n=state[536].item()
                assert n==[0,256,512][mode],(mode,n)
                if n:
                    # Equal vote count, more recent pages win, chronology restored.
                    chosen=list(range(64-n//32,64))
                    assert state[8:8+n//32].tolist()==chosen
                    tr=k[:,2048-n:2048,0,:].clone()
                    q0=16384-8-2047
                    ix=slice((1-q0)%2,None,2)
                    tr[:,ix]=torch.cat([-tr[:,ix,64:],tr[:,ix,:64]],-1)
                    assert torch.equal(tr,bank[:,:n,:128])
                    assert torch.equal(v[:,2048-n:2048,0,:],bank[:,:n,128:])
                log.append(dict(rank=rank,mode=mode,positions=n,correct=1,stale=0))
            print('H11 far unit pass',rank,flush=True)
    with Path(__file__).with_name('far-unit.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=log[0]);out.writeheader();out.writerows(log)
if __name__=='__main__':run()

