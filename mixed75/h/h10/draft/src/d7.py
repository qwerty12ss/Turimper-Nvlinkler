"""H9 TP2 single-query K7 drafter, no change to the verifier's logits."""
import torch,ctypes as C,numpy as np
from pathlib import Path
import index7
root=Path(__file__).parent
mode='R'
variants='RP'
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
d3_enabled=False
_tiles10=None
_warned_tiles=False

def _init_d3(w,rank):
    # Called once in the P warmup outside capture. Both TP workers must select
    # the same tree before the P graph is captured. R and native verification
    # remain unchanged. No communication is added to a decode iteration.
    global tree,d3_enabled
    from vllm.distributed.parallel_state import get_tp_group
    group=get_tp_group()
    if group.world_size!=2 or group.cpu_group is None:
        print("H10 D3 unavailable, keeping H9",rank,"unsupported TP group",flush=True)
        return
    try:
        import d3_adapter
        lib,why=d3_adapter.load(root,torch.cuda.get_device_capability(w.device),method)
    except (ImportError,AttributeError,OSError,RuntimeError,ValueError) as err:
        lib,why=None,type(err).__name__
    # Compare the stage and full fit fingerprint, with no object serialization.
    vote=[3,*bytes.fromhex(why)] if lib is not None else [0]*33
    local=torch.tensor(vote,dtype=torch.int32,device="cpu")
    votes=[torch.empty_like(local),torch.empty_like(local)]
    torch.distributed.all_gather(votes,local,group=group.cpu_group)
    if lib is None or not torch.equal(votes[0],votes[1]):
        print("H10 D3 unavailable, keeping H9",rank,why if lib is None else "TP mismatch",flush=True)
        return
    tree=lib
    d3_enabled=True
    print("H10 D3 init",rank,"stage",3,"fit",why[:16],flush=True)

def retain10(tmp):
    global _tiles10
    if d3_enabled and updating:
        if (tmp.dtype==torch.float32 and tmp.is_contiguous() and tmp.shape==(8,61,2)
                and not torch.cuda.is_current_stream_capturing()):
            _tiles10=tmp
        else:
            _tiles10=None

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
    _init_d3(w,rank)
    print('H9 projection',rank,N,method,flush=True)
def bind(x,w,rank):
    init(w,rank)
    if method<0:
        return torch.nn.functional.linear(x,slim)
    return index7.head(x,w,chosen,method)
def restore(idx):
    return index7.recover(idx.contiguous(),chosen)
def prepare(req):
    global mode,updating,rank_base,slots,present,cursor,_tiles10
    _tiles10=None
    mode='L'
    params=req.sampling_params
    if params.temperature!=0 or params.structured_outputs is not None:
        mode='R'
    updating=mode=='L'
    if updating:
        assert method==-1
        mode='P' # same captured graph and state layout
    rank=torch.distributed.get_rank()
    rank_base=rank*124160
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
        else:
            chosen.copy_(torch.from_numpy(arr))
    rc=tree.reset_policy(torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    print('H10 D3 active' if d3_enabled and updating else 'H9 active',
          'L' if updating else mode,rank,flush=True)

def play(graph):
    graph.replay()

updating=False
online=C.CDLL(str(root/'online.so'))
online.online7.argtypes=[P,P,C.c_int]+[P]*7
def learn(tokens,count):
    global _tiles10,_warned_tiles
    if not updating:return
    assert tokens.dtype==count.dtype==torch.int32 and tokens.is_contiguous() and tokens.numel()==8
    if d3_enabled:
        import wide
        assert wide.path.dtype==torch.int32 and wide.path.is_contiguous()
        tiles=_tiles10
        _tiles10=None
        if tiles is None and not _warned_tiles:
            print("H10 D3 no argmax tiles, only confirmed IDs for this step",rank_base//124160,flush=True)
            _warned_tiles=True
        rc=tree.online10(tokens.data_ptr(),count.data_ptr(),rank_base,head_weight.data_ptr(),
                         slim.data_ptr(),chosen.data_ptr(),slots.data_ptr(),present.data_ptr(),
                         cursor.data_ptr(),tiles.data_ptr() if tiles is not None else None,
                         wide.path.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        return
    rc=online.online7(tokens.data_ptr(),count.data_ptr(),rank_base,head_weight.data_ptr(),
                      slim.data_ptr(),chosen.data_ptr(),slots.data_ptr(),present.data_ptr(),
                      cursor.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
