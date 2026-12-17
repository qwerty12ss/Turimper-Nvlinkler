"""Single-request SM75 TP2 tree verification. Keep selection and commit on GPU."""
from pathlib import Path
import ctypes as ct
import d7,k7log
import os
import torch
import triton
import triton.language as tl

enabled = os.getenv('HYBRID_TREE') == '1'
tree = None
bindings = {}
tables = None
last_keys = None

def init():
    global tree, path, steps, stats, library, tables, chain, original_draft
    if not enabled or tree is not None:
        return
    steps=torch.arange(8, dtype=torch.int64, device="cuda")
    tree=torch.zeros((8,16), dtype=torch.int32, device="cuda")
    tree[:,8]=steps-1
    tree[:,9]=steps
    tree[:,:8]=steps
    path=steps.int()
    global deltalib,delta19
    deltalib=ct.CDLL(str(Path(__file__).resolve().with_name('libdelta.so')))
    deltalib.finish_delta.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    deltalib.verify_rows.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int,ct.c_void_p]
    delta19=ct.CDLL(str(Path(__file__).resolve().with_name('delta19.so')))
    delta19.finish_delta.argtypes=[ct.c_int]+deltalib.finish_delta.argtypes
    delta19.verify_rows.argtypes=deltalib.verify_rows.argtypes
    print("GDN CUDA SM75 loaded",deltalib._name,flush=True)
    global prepared_tree
    prepared_tree=torch.empty_like(tree)
    chain=tree.clone()
    original_draft=torch.empty(7,device="cuda",dtype=torch.int32)
    stats=torch.zeros(20,dtype=torch.int32,device="cuda")
    library=ct.CDLL(str(Path((Path(__file__).parent/'runtime').read_text().strip())/'libtree75.so'))
    ptr=ct.c_void_p
    library.reset_policy.argtypes=[ptr]
    library.get_shadow.argtypes=[ptr,ct.c_int,ptr]
    library.get_policy.argtypes=[ptr,ct.c_int,ptr]
    library.propose_tree.argtypes=[ptr]*5
    library.walk_tree.argtypes=[ptr]*8
    library.commit_tree.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr,ptr]
    tables=None

def active(rows):
    import k7_routes
    return tree is not None and rows==8 and not (k7_routes.pool and k7_routes.pool.hot.live)

def stream():
    return torch.cuda.current_stream().cuda_stream

def check(rc):
    if rc: raise RuntimeError(f"CUDA lattice failure {rc}")

def propose(ids,scores,draft,unary,anchor):
    assert ids.shape==(1,7,16) and draft.numel()==7 and scores.numel()==1792
    ids=ids.int().contiguous()
    scores=scores.float().contiguous()
    original_draft.copy_(draft.view(-1))
    packed=torch.empty(7,dtype=torch.int32,device=ids.device)
    if d7.mode in ('P','T','Q'):
        unary=unary.float().contiguous()
        check(d7.tree.propose_tree(tree.data_ptr(),ids.data_ptr(),scores.data_ptr(),unary.data_ptr(),packed.data_ptr(),stream(),anchor.data_ptr()))
    else:
        check(library.propose_tree(tree.data_ptr(),ids.data_ptr(),scores.data_ptr(),
                               packed.data_ptr(),stream()))
    draft.copy_(packed.view_as(draft))

def register(kind,dest,offsets,columns,stride=1,src=None):
    if not torch.cuda.is_current_stream_capturing():
        return
    assert offsets.numel()==(9 if kind=='ssm' else 8) and offsets.dtype==torch.long
    mode=1 if kind=='ssm' else (2 if src is not None else 0)
    src=dest if src is None else src
    assert src.dtype==dest.dtype
    descriptor=[src.data_ptr(),dest.data_ptr(),offsets.data_ptr(),columns,
                stride,dest.element_size(),mode]
    # The vLLM hybrid cache gives multiple layers the same data_ptr.
    # Disjoint page-table indices identify individual layers.
    bindings[(kind,len(bindings))]=(descriptor,src,dest,offsets)

def start():
    if torch.cuda.is_current_stream_capturing():
        bindings.clear()

def recurrent(state,indices):
    assert state.dtype==torch.float32 and state[0].is_contiguous()
    assert state[0].numel()==16*128*128
    # Tail stores eight output page offsets plus the pre-window input.
    # Populated on the device on every graph replay, never from host state.
    terms=state.new_empty(8*16*260+18)
    register('ssm',state,terms[-18:].view(torch.int64),state[0].numel(),src=terms)
    return terms

def history(state,indices,start):
    row=indices.reshape(-1)[0].long()
    offsets=row*state.stride(0)+(steps+start)*state.stride(2)
    register('history',state,offsets,state.shape[1],state.stride(1))

def paged(name,cache,slots,src=None):
    assert cache.shape[2]==1 and cache.stride(-1)==1 and slots.numel()==8
    slots=slots.long()
    offset=(slots//cache.shape[1])*cache.stride(0)+(slots%cache.shape[1])*cache.stride(1)
    register(name,cache,torch.where(slots<0,-1,offset),cache.shape[-1],src=src)

def prepare_tables():
    from collections import Counter
    global tables
    counts=Counter(name for name,_ in bindings)
    print("Tree commit groups",counts,flush=True)
    assert counts=={'ssm':30,'history':31,'kv':10,'raw':10,'compressed':10},counts
    tables=[]
    for large in (False,True):
        rows=[desc for (name,_),(desc,*_) in bindings.items() if (name=='ssm')==large]
        tables.append((torch.tensor(rows,dtype=torch.long,device="cuda"),max(d[3] for d in rows)))

def verify(target,input_batch,sampled,count):
    assert target.numel()==8 and input_batch.num_draft_tokens==7
    assert input_batch.num_reqs==1 and input_batch.input_ids.numel()==8
    if tables is None:
        prepare_tables()
    ids=input_batch.input_ids.int().contiguous()
    target=target.int().contiguous()
    out=torch.empty_like(ids)
    check((d7.tree if d7.mode in ('P','T','Q') else library).walk_tree(tree.data_ptr(),target.data_ptr(),ids.data_ptr(),
                            path.data_ptr(),out.data_ptr(),count.data_ptr(),
                            stats.data_ptr(),stream()))
    import window18
    window18.learn(d7,out,count)
    k7log.emit(path,count)
    commit(count)
    sampled.copy_(out.view_as(sampled))
    input_batch.input_ids.copy_(ids.index_select(0,path))


def commit(count):
    if tables is None:
        prepare_tables()
    for group,cols in tables:
        if cols==16*128*128:
            assert len(group)==30
            if globals().get("graph14_key") in ("b","s","U","V"):
                check(delta19.finish_delta(8128,group.data_ptr(),len(group),path.data_ptr(),count.data_ptr(),stream()))
            else:check(deltalib.finish_delta(group.data_ptr(),len(group),path.data_ptr(),count.data_ptr(),stream()))
            continue
        check(library.commit_tree(group.data_ptr(),len(group),cols,path.data_ptr(),count.data_ptr(),stream()))


branched = False

def new_request(request):
    global branched, safe_steps, structured
    reset()
    d7.prepare(request)
    branched = False
    path.copy_(steps)
    tree.copy_(chain)
    params = request.sampling_params
    structured = params.structured_outputs is not None
    # Bound how many future logits can be computed without reaching the
    # thinking cap. Count partial reasoning supplied by a resumed prompt.
    safe_steps = params.thinking_token_budget
    if safe_steps is not None:
        for i, token in enumerate(reversed(request.prefill_token_ids)):
            if token == 248069:
                break
            if token == 248068:
                safe_steps -= i
                break


def choose_proposal(runner, batch, drafts, count):
    global branched, safe_steps
    if count == 0:
        return
    # Only use a tree when the next full window is guaranteed to take the
    # sharded greedy verifier. A linear proposal keeps vLLM's native sampler
    # for penalties, sampling, grammars, logprobs and near a reasoning limit.
    branched = (count == 7 and not structured and runner.use_tp_greedy_verify
        and runner.batch_sharder is None and (safe_steps is None or safe_steps > 8)
        and runner.rejection_sampler.supports_greedy_ids(batch, proposing=True))
    if safe_steps is not None:
        safe_steps -= 8
    if not branched:
        drafts.view(-1).copy_(original_draft)
        tree.copy_(chain)
        path.copy_(steps)


def gather(values):
    if values is None: return None
    if isinstance(values,(list,tuple)):
        return type(values)(gather(v) for v in values)
    assert values.shape[0]==8,values.shape
    return values.index_select(0,path)

def reset():
    stats.zero_()
    check(library.reset_policy(stream()))

def report():
    import qsa10
    qsa10.report()
    a=stats.tolist()
    return dict(disagreement=a[0],windows=a[1],accepted=a[2],side=a[3],side_windows=a[4],
                branched=a[5],mean_depth=a[6]/max(a[1],1),max_width=a[7:12],accepted_hist=a[12:])

# Each of eight nodes may close a different group of four. Score only the
# groups ending in this window here. The existing WMMA index covers history.
@triton.jit
def _local_scores(Q,Keys,Positions,Tree,Logits,
                  QR:tl.constexpr,QH:tl.constexpr,ROW:tl.constexpr):
    node=tl.arange(0,16)
    d=tl.arange(0,128)
    heads=tl.arange(0,32)
    key=tl.load(Keys+node[:,None]*128+d[None,:],mask=node[:,None]<8,other=0.)
    query=tl.load(Q+(heads[None,:]//4)*QR+(heads[None,:]%4)*QH+d[:,None])
    product=tl.dot(key,query,out_dtype=tl.float32)
    dot=tl.sum(tl.reshape(tl.maximum(product,0.),(16,8,4)),axis=2)
    base=tl.load(Positions)
    rows=tl.arange(0,8)
    depth=tl.load(Tree+rows*16+9)
    for k in tl.static_range(2):
        col=base//4+k
        end=col*4+3-base
        ancestor=tl.load(Tree+rows*16+end,mask=end<=depth,other=-1)
        score=tl.sum(tl.where(node[:,None]==ancestor[None,:],dot,0.),axis=0)
        tl.store(Logits+rows*ROW+col,score,mask=end<=depth)

def overlay(q,z):
    keys,position=last_keys
    _local_scores[(1,)](q,keys,position,tree,z,q.stride(0),q.stride(1),z.stride(0),num_warps=1)

def candidates(keys,raw_cache,raw_slots,compression,slots,base,kv,kv_slots):
    global last_keys
    keys=keys.contiguous()
    last_keys=(keys,base)

    global prepared
    assert prepared is None
    if mode=='A':
        paged('raw',raw_cache,raw_slots)
        paged('compressed',compression,slots,keys)
        paged('kv',kv,kv_slots)
        return
    import addr75
    if mode in ('B','S'):
        prepared=keys.new_empty((1048576,),dtype=torch.uint8)
    a,b,c=addr75.apply((raw_cache,raw_slots),(compression,slots),(kv,kv_slots),prepared)
    register('raw',raw_cache,a,raw_cache.shape[-1])
    register('compressed',compression,b,compression.shape[-1],src=keys)
    register('kv',kv,c,kv.shape[-1])

variants='ABS'
mode='A'
prepared=None
banks={}
def activate(which):
    global mode,tables,bindings,graph14_key
    assert which in banks,which
    graph14_key=which
    mode={'b':'B','s':'S','U':'B','V':'S'}.get(which,which)
    bindings,tables=banks[which]
    print('H14 key',which,flush=True)
    import qsa10
    qsa10.configure(mode)
    print("H6 graph selected",mode,flush=True)

