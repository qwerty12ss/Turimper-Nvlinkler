"""Single-stream FP8 hot prefill and graph-safe decode cache for D."""
import os,json,re
from pathlib import Path
import torch
import check_projection
import h13
ROOT=Path(os.environ['ART_RUN'])
CFG=json.loads((ROOT/'env.json').read_text())
MODE=CFG['Q4_CACHE_ARM']
CHUNK=int(CFG['BATCH_TOKENS'])
COUNT=int(CFG['Q4_INPUT_K'])*1024//CHUNK
AUDIT=False
collector=None
expected=0
pre_counts=None;borrow=None;pool=None;MAP={};BANKS={};seen=set()
tag=None; size=0; total=0; pages=0; graph=0; other={}; layer_stats={}
def setup(model):
 global rank,current,ring,pool,collector
 rank=torch.distributed.get_rank()
 for name,p in model.named_parameters():
  m=re.search(r'\.layers\.(\d+)\.mlp\.experts\.routed_experts\.(w13_weight|w2_weight|w13_weight_scale|w2_weight_scale)$',name)
  if m:
   l=int(m[1]); BANKS.setdefault(l,{})[m[2]]=p
   if m[2]=='w13_weight':MAP[p.data_ptr()]=l
 assert len(MAP)==len(BANKS)==40
 import hcfast
 hcfast.install(model)
 import window18
 window18.install(model)
 current=torch.full((40,8,8),-1,dtype=torch.int32,device='cuda')

 if CFG.get('HYBRID_EMBED')=='1':
  from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
  from placement import capture
  [(name,p)]=[(name,p) for name,p in model.named_parameters() if name.endswith('language_model.model.embed_tokens.weight')]
  assert p.nbytes==508559360 and p.is_cuda and p.dtype==torch.float16
  pin=torch.empty_like(p,device='cpu',pin_memory=True)
  pin.copy_(p)
  model._q4_embedding_pin=pin
  p.data=get_accelerator_view_from_cpu_tensor(pin)
  p._vllm_is_uva_offloaded=True
  capture(model)
  torch.cuda.empty_cache()
  print('UVA input embedding',rank,name,p.nbytes,flush=True)
 if CFG.get('HYBRID_PRECOUNTS')=='1':
  global pre_counts
  from pre_counts import Histogram
  pre_counts=Histogram(COUNT,CHUNK)
 if MODE=='dynamic':
  from cache_pool import Pool
  for _,mod in model.named_modules():
   p=getattr(mod,'w13_weight',None)
   if isinstance(p,torch.Tensor) and p.data_ptr() in MAP:
    b=BANKS[MAP[p.data_ptr()]]
    for k in ('w13_weight_scale','w2_weight_scale'):
     if k not in b:b[k]=getattr(mod,k)
  from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
  initial=ROOT/f'rank{rank}.json'
  backing=json.loads(initial.read_text())['banks']
  for l,bank in BANKS.items():
   for key in ('w13_weight','w2_weight'):
    if backing[str(l)][key]['backing']=='device':
     p=bank[key]
     pin=torch.empty_like(p,device='cpu',pin_memory=True)
     pin.copy_(p)
     if key=='w13_weight':del MAP[p.data_ptr()]
     bank['_pin_'+key]=pin
     p.data=get_accelerator_view_from_cpu_tensor(pin)
     p._vllm_is_uva_offloaded=True
     if key=='w13_weight':MAP[p.data_ptr()]=l
  initial.rename(ROOT/f'load_rank{rank}.json')
  from placement import capture
  pool=Pool(BANKS,ROOT,rank,model)
  import mixed
  mixed.install(pool)
  from vllm.gate16_runtime import initialize as initialize_gate
  initialize_gate(model,pool)
  if CFG.get('HYBRID_BORROW')=='1':
   global borrow
   from borrow import Borrow
   borrow=Borrow(pool,model)
   if CFG.get("HYBRID_PREPOOL")=="1":
    from prepool import Prepool
    pool.hot=Prepool(pool,borrow,COUNT)
  capture(model)
 global masked
 masked=torch.empty_like(current)
 if rank == 0 and os.getenv('EXPERT_MAP_DB'):
  from expert_hist import Collector
  collector = Collector(os.environ['EXPERT_MAP_DB'], CHUNK)
  print('FP8 expert histogram enabled on TP0',flush=True)
 print('K7 trace ready',rank,MODE,len(BANKS),flush=True)

def record(impl, w1, w2, ids, original=None):
    if original is None: original=ids
    if not MAP:
        return None
    layer = MAP[w1.data_ptr()]
    if pool.hot.live:
        if collector is not None:
            collector.before(layer, original)
        if getattr(pool,"_quick14",False):
            return pool.hot.before(layer, ids)
        if layer != pool.hot.full:
            return pool.hot.before(layer, ids)
        return None, *pool.prefill[layer]
    if ids.shape[0] <= 8 and (pool.ready or ids.shape[0] == 8):
        # The LRU kernel consumes eight positions, including any padding.
        logical = current[layer] if collector is None else masked[layer]
        if len(ids)!=8: logical.copy_(ids[:1].expand_as(logical))
        logical[:len(ids)].copy_(ids)
        if collector is not None:
            current[layer][:len(ids)].copy_(original)
        return pool.select(layer, impl, w1, w2, logical, logical, False, False)
    return pool.select(layer, impl, w1, w2, ids, current[layer], False, False)


def finish():
    import window18
    window18.pack(False)
    global tag, total, graph, other
    if tag is None:
        return
    import d7
    d7.finish()
    import wide
    # Cancellation may arrive between any two chunks, before cache handoff.
    if borrow.active:
        borrow.slice.copy_(borrow.back, non_blocking=True)
        pool.prefill.pop(borrow.index)
        borrow.active = False
    h13.finish(pool,borrow)
    pool.hot.live = False
    pool.ready = False
    if rank == 0:
        if collector is not None:
            collector.finish(graph,expected)
        report = wide.report()
        import mixed
        print("SM75 H finished", "unique routes by format [FP8,NVFP4,masked]",mixed.stats.sum(dim=1).tolist(), "chunks", borrow.calls, "graphs", graph,
              "wide", report["windows"], "branched", report["branched"],
              "mismatch", report["disagreement"], flush=True)
    tag = None
    total = graph = 0
    other = {}


def begin(scheduler):
    global tag, remaining, COUNT, expected
    if not MAP:
        return
    if scheduler.finished_req_ids:
        finish()
    if not scheduler.scheduled_new_reqs:
        return
    finish()
    import wide, prefill75
    request, = scheduler.scheduled_new_reqs
    remaining = len(request.prefill_token_ids) - request.num_computed_tokens
    expected = remaining
    if collector is not None:
        collector.start(request)
    COUNT = (remaining + CHUNK - 1) // CHUNK
    tag = True
    import boot14
    boot14.begin(pool,borrow,remaining,CHUNK,rank,scheduler)
    h13.start(pool,borrow,remaining,CHUNK,rank)
    import k6audit
    k6audit.start()
    import k7log
    k7log.start()
    wide.new_request(request)
    prefill75.calls = 0
    prefill75.tests.clear()
    borrow.calls = borrow.skips = 0
    import mixed
    mixed.stats.zero_()
    pool.hot.counts.zero_()
    pool.hot.calls = [0]*40
    pool.hot.chunks = pool.hot.counts.shape[1]
    h13.enter(pool,borrow)


def end(padded, full, real):
    global remaining, total, graph
    if tag is None:
        return
    if pool.hot.live:
        remaining -= real
        borrow.calls += 1
        other[f'{CHUNK}/{CHUNK}/0'] = borrow.calls
        if remaining <= 0:
            # Hot counts are bounded diagnostic scratch. The real number of
            # chunks also depends on the multimodal scheduler.
            pool.hot.chunks = borrow.calls
            h13.handoff(pool,borrow)
            import window18
            window18.start()
    else:
        if collector is not None:
            collector.decode(current, real)
        total += 1
        graph += int(full)
