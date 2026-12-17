"""Private TP2 single-query K7 experiment, no change to the verifier's logits."""
import torch,json,ctypes as C,os,numpy as np
from pathlib import Path
import index7
root=Path(__file__).parent
mode='R'
variants='RP'
dest=None
method=int((root/'method7').read_text())
N=24576
head_weight=order=chosen=slim=None
P=C.c_void_p
refresh=C.CDLL(str(root/'refresh9.so'))
refresh.refresh9.argtypes=[P]*5
tree=C.CDLL(str(root/'tree7.so'))
tree.propose_tree.argtypes=[P]*6
tree.walk_tree.argtypes=[P]*8
tree.reset_policy.argtypes=[P]
# Laboratory only. Per-request switches are read once before graph replay.
# Callers must stage both files before issuing a request to either TP rank.
tree.config10.argtypes=[C.c_int,C.c_int,P]
tree.fetch10.argtypes=[P,P]
tree.online10.argtypes=[P,P,C.c_int]+[P]*9
probe10=stage10=0
tiles10=None
fit_digest=None
def setup10():
    import hashlib
    global stage10,probe10,tiles10,fit_digest
    def read(key):
        p=root/key
        return int(p.read_text().strip()) if p.is_file() else 0
    stage10=read('draft_mode') if updating else 0
    probe10=read('draft_diag') if updating else 0
    assert stage10 in (0,1,2,3) and probe10 in (0,1)
    tiles10=None
    # Mode 0 never consumes a fitted coefficient.
    if stage10:
        fit=np.fromfile(root/'draft_fit.bin',dtype='<f4')
        assert fit.shape==(60,) and np.isfinite(fit).all()
        assert np.all((fit[:56]>0)&(fit[:56]<=1)) and np.max(np.abs(fit[56:]))<=.5
    else:
        fit=np.zeros(60,dtype=np.float32)
    fit_digest=hashlib.sha256(fit.tobytes()).hexdigest()[:16]
    assert not torch.cuda.is_current_stream_capturing()
    rc=tree.config10(stage10,probe10,fit.ctypes.data)
    if rc:raise RuntimeError(('draft.config',rc))
    if updating:
        print('H10 draft stage',stage10,'diag',probe10,'fit',fit_digest,'rank',rank_base//124160,flush=True)

def retain10(tmp):
    global tiles10
    if updating and (stage10>=2 or probe10):
        assert tmp.dtype==torch.float32 and tmp.is_contiguous() and tmp.shape==(8,61,2)
        assert not torch.cuda.is_current_stream_capturing()
        tiles10=tmp

def report10():
    global tiles10
    tiles10=None
    if not updating or not probe10:return
    rank=rank_base//124160
    counters=np.zeros(64,dtype=np.int32)
    rows=np.empty((16384,36),dtype=np.float32) if rank==0 else None
    torch.cuda.current_stream().synchronize()
    rc=tree.fetch10(counters.ctypes.data,rows.ctypes.data if rank==0 else None)
    if rc:raise RuntimeError(('draft.fetch',rc))
    h=counters.tolist()
    result=dict(mode=stage10,rank=rank,fit=fit_digest,
                windows=h[0],accepted=h[1],rows=h[2],full7=h[3],
                stopping_token_in_raw16=h[4],stopping_token_missing_raw16=h[5],
                last_node_without_frontier=h[6],still_present_in_expanded_row=h[7],
                removed_by_injection=h[8],parent_width_4=h[9],
                coverage_hits=h[10],injection_hits=h[11],inconsistent_accepted=h[12],
                histogram=h[16:24],present_by_depth=h[24:31],missing_by_depth=h[32:39],
                local_ineligible=h[40],local_in_head=h[41],local_missing=h[42],
                parent_has_no_children=h[43],local_forecasts=h[44],local_forecasts_later_seen=h[45],
                no_tile_buffer=h[46],owned_target_rows=h[47],winner_tile_mismatch=h[48],
                confirmed_swaps=int(cursor.item()),truncated_rows=max(0,h[2]-16384))
    if rank==0:
        data=rows[:h[2]]
        f=dest/'draft_fit.tmp'
        with f.open('wb') as fp:
            np.save(fp,data,allow_pickle=False)
        f.replace(dest/'draft_fit.npy')
    f=dest/f'draft{rank}.tmp'
    f.write_text(json.dumps(result,indent=2)+'\n')
    f.replace(dest/f'draft{rank}.json')
    print('H10 draft summary',json.dumps(result),flush=True)

def init(w,rank):
    global head_weight,order,chosen,slim
    if head_weight is not None:
        assert head_weight.data_ptr()==w.data_ptr()
        return
    assert w.shape==(124160,2048) and w.dtype==torch.half and w.is_contiguous()
    assert not torch.cuda.is_current_stream_capturing()
    head_weight=w
    order=np.fromfile(root/f'map{rank}.bin',np.int32)
    assert len(order)==(100864 if rank else 98304) and len(np.unique(order))==len(order) and order.max()<124160 and order.min()>=0
    chosen=torch.tensor(np.sort(order[:N]),device=w.device)
    if method<0:slim=w.index_select(0,chosen)
    print('H7 projection',rank,N,method,flush=True)
def bind(x,w,rank):
    init(w,rank)
    if method<0:
        return torch.nn.functional.linear(x,slim)
    return index7.head(x,w,chosen,method)
def restore(idx):
    return index7.recover(idx.contiguous(),chosen)
def prepare(req):
    global mode,dest,events,metrics,updating,rank_base,slots,present,cursor
    config=json.loads((root/'active7.json').read_text())
    mode=config['mode']
    assert mode in ('R','P','L')
    params=req.sampling_params
    if params.temperature!=0 or params.structured_outputs is not None:
        mode='R'
    updating=mode=='L'
    if updating:
        assert method==-1
        mode='P' # same captured graph and state layout
    rank=torch.distributed.get_rank()
    rank_base=rank*124160
    events=[]
    metrics=config.get('meter',False)
    dest=Path(config['path'])
    assert dest.is_dir() and dest.is_relative_to('/dev/shm')
    if mode in ('F','P'):
        assert head_weight is not None
        # Use the final part of the actual request. No decoding history from other requests.
        toks=np.asarray(req.prefill_token_ids[-16384:],dtype=np.int64)-rank*124160
        toks=toks[(toks>=0)&(toks<124160)]
        mask=np.zeros(124160,dtype=bool)
        mask[order]=True
        mask[order[:N-4096]]=False
        actual=toks[mask[toks]]
        # Stable with respect to the prompt, including prefix cache hits.
        _,ix=np.unique(actual[::-1],return_index=True)
        recent=actual[::-1][np.sort(ix)[:4096]]
        mask[recent]=False
        arr=np.concatenate((order[:N-4096],recent,order[mask[order]][:4096-len(recent)])).astype(np.int32)
        assert len(arr)==N
        if updating:tail=arr[-512:][::-1].copy()
        arr.sort()
        if updating:
            slots=torch.tensor(np.searchsorted(arr,tail).astype(np.int32),device=chosen.device)
            flags=np.zeros(124160,dtype=np.uint8)
            flags[arr]=1
            present=torch.tensor(flags,device=chosen.device)
            cursor=chosen.new_zeros(1)
        assert np.all(arr[1:]>arr[:-1])
        if method<0:
            nxt=torch.from_numpy(arr).to(chosen.device)
            assert chosen.numel()==24576 and chosen.dtype==nxt.dtype==torch.int32
            assert slim.shape==(24576,2048) and slim.is_contiguous()
            rc=refresh.refresh9(head_weight.data_ptr(),nxt.data_ptr(),chosen.data_ptr(),
                                slim.data_ptr(),torch.cuda.current_stream().cuda_stream)
            if rc:raise RuntimeError(rc)
            if config.get('audit',False):
                assert torch.equal(nxt,chosen)
                for j in range(0,N,512):
                    expected=head_weight.index_select(0,nxt[j:j+512])
                    assert torch.equal(expected.view(torch.int16),slim[j:j+512].view(torch.int16))
                print('H9 refresh verified',rank,N,flush=True)
        else:
            chosen.copy_(torch.from_numpy(arr))
    rc=tree.reset_policy(torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    setup10()
    print('H7 active','L' if updating else mode,rank,flush=True)
events=[]
metrics=False
def play(graph):
    if not metrics:
        graph.replay()
    else:
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();graph.replay();b.record()
        events.append((a,b))
def finish():
    report10()
    if updating:
        print('H7 promoted',rank_base//124160,int(cursor.item()),flush=True)
    if metrics and events:
        events[-1][1].synchronize()
        r=torch.distributed.get_rank()
        t=np.array([a.elapsed_time(b) for a,b in events],dtype=np.float64)
        np.save(dest/f'times{r}.npy',t)
        print('H7 events',mode,r,len(t),float(np.median(t)),flush=True)
    events.clear()

updating=False
online=C.CDLL(str(root/'online.so'))
online.online7.argtypes=[P,P,C.c_int]+[P]*7
def learn(tokens,count):
    global tiles10
    if not updating:return
    assert tokens.dtype==count.dtype==torch.int32 and tokens.is_contiguous() and tokens.numel()==8
    if stage10>=2 or probe10:
        import wide
        assert wide.path.dtype==torch.int32 and wide.path.is_contiguous()
        ptr=tiles10.data_ptr() if tiles10 is not None else None
        rc=tree.online10(tokens.data_ptr(),count.data_ptr(),rank_base,head_weight.data_ptr(),
                      slim.data_ptr(),chosen.data_ptr(),slots.data_ptr(),present.data_ptr(),
                      cursor.data_ptr(),ptr,wide.path.data_ptr(),torch.cuda.current_stream().cuda_stream)
        tiles10=None
        if rc:raise RuntimeError(rc)
        return
    rc=online.online7(tokens.data_ptr(),count.data_ptr(),rank_base,head_weight.data_ptr(),
                      slim.data_ptr(),chosen.data_ptr(),slots.data_ptr(),present.data_ptr(),
                      cursor.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
