import os,json,ctypes as ct,torch
from pathlib import Path
from cache_pool import check,stream
import radix
here=Path(__file__).resolve().parent
def install(p):
 global bank,stats,lib,joint_lib,fp8_filter,fp8_ignored
 cfg=json.loads((here/'mix.json').read_text())
 pct=cfg['pct'];rank=p.rank
 local=Path(os.environ["MIXED75_PACKS"])
 meta=json.loads((local/f'packed{pct}-{rank}.json').read_text())
 file=local/f'pack{pct}-{rank}'
 assert file.stat().st_size==2717947712
 packed=torch.from_file(str(file),size=file.stat().st_size,dtype=torch.uint8).cuda()
 bank={}
 fp8_filter={}
 fp8_ignored={}
 for l,ids in enumerate(cfg['ids']):
  emap=torch.full((256,),-1,dtype=torch.int32)
  if ids:
   emap[ids]=torch.arange(len(ids),dtype=torch.int32)
   views=tuple(packed[a:a+b].view(getattr(torch,dtype)).view(shape) for a,b,dtype,shape in meta[str(l)])
   assert all(t.shape[0]==len(ids) for t in views)
   assert not set(ids).intersection(p.layout['seed'][l])
  else:views=()
  bank[l]=(views,emap.cuda(),p.layout['seed'][l][0])
  fp8_filter[l]=torch.arange(256,dtype=torch.int32,device='cuda').masked_fill(bank[l][1]>=0,-1)
  if ids:fp8_ignored[l]=ids[0]
 stats=torch.zeros((2,40,3),device='cuda',dtype=torch.int32)
 lib=ct.CDLL(str(here/'.build/liboverlap.so'))
 P=ct.c_void_p;I=ct.c_int
 lib.split.argtypes=[P]*5+[I,P,I,P];lib.split.restype=I
 joint_lib=ct.CDLL(str(here/'h12_sum.so'))
 joint_lib.prepare_mask12.argtypes=[P]*7+[I,P]
 print('H5 joint routes K7 ready',rank,flush=True)
 from vllm.h12route import initialize_fill
 initialize_fill(p)
 print('MIXED_PACK',rank,pct,sum(len(i) for i in cfg['ids']),packed.numel(),flush=True)
def joint(l,ids,routes):
 from vllm.h12route import consume
 prepared=consume(l,ids,routes)
 if prepared is not None:return prepared
 assert ids.shape==(8,8) and ids.dtype==torch.int32 and ids.is_contiguous()
 _,fmt,backup=bank[l]
 assert 0<=backup<256
 tracing=routes.collector is not None
 logical=(routes.masked if tracing else routes.current)[l]
 original=routes.current[l].data_ptr() if tracing else 0
 tasks=ids.new_empty(64,4)
 count=ids.new_empty(6)
 check(joint_lib.prepare_mask12(ids.data_ptr(),fmt.data_ptr(),logical.data_ptr(),original,
       tasks.data_ptr(),count.data_ptr(),stats[1,l].data_ptr(),backup,stream()))
 return logical,(tasks,count)
def route(l,x,ids,prob,live,defer=False):
 weights,m,backup=bank[l]
 assert ids.dtype==torch.int32 and prob.dtype==torch.float32 and ids.is_contiguous() and prob.is_contiguous()
 # The result must be computed before Humming reuses the input workspace.
 import pp20
 if weights and not defer and pp20.special(l,x,ids,prob,live):
  z=radix.invoke(weights,x,ids,prob,m,stable_rows=live,moe_sum=pp20.raw)
 else:z=radix.invoke(weights,x,ids,prob,m,stable_rows=live) if weights and not defer else None
 aid=torch.empty_like(ids);aw=torch.empty_like(prob)
 check(lib.split(ids.data_ptr(),prob.data_ptr(),m.data_ptr(),aid.data_ptr(),aw.data_ptr(),ids.numel(),stats[int(not live),l].data_ptr(),backup,stream()))
 return aid,aw,z
