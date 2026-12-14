import os,json,ctypes as ct,torch
from pathlib import Path
from cache_pool import check,stream
import radix
here=Path(__file__).resolve().parent
def install(p):
 global bank,stats,lib
 cfg=json.loads((here/'mix.json').read_text())
 pct=cfg['pct'];rank=p.rank
 local=Path(os.environ["MIXED75_PACKS"])
 meta=json.loads((local/f'packed{pct}-{rank}.json').read_text())
 file=local/f'pack{pct}-{rank}'
 assert file.stat().st_size==2717947712
 packed=torch.from_file(str(file),size=file.stat().st_size,dtype=torch.uint8).cuda()
 bank={}
 for l,ids in enumerate(cfg['ids']):
  emap=torch.full((256,),-1,dtype=torch.int32)
  if ids:
   emap[ids]=torch.arange(len(ids),dtype=torch.int32)
   views=tuple(packed[a:a+b].view(getattr(torch,dtype)).view(shape) for a,b,dtype,shape in meta[str(l)])
   assert all(t.shape[0]==len(ids) for t in views)
   assert not set(ids).intersection(p.layout['seed'][l])
  else:views=()
  bank[l]=(views,emap.cuda(),p.layout['seed'][l][0])
 stats=torch.zeros((2,40,3),device='cuda',dtype=torch.int32)
 lib=ct.CDLL(str(here/'.build/liboverlap.so'))
 P=ct.c_void_p;I=ct.c_int
 lib.split.argtypes=[P]*5+[I,P,I,P];lib.split.restype=I
 print('MIXED_PACK',rank,pct,sum(len(i) for i in cfg['ids']),packed.numel(),flush=True)
def route(l,x,ids,prob,live,defer=False):
 weights,m,backup=bank[l]
 assert ids.dtype==torch.int32 and prob.dtype==torch.float32 and ids.is_contiguous() and prob.is_contiguous()
 # The result must be computed before Humming reuses the input workspace.
 z=radix.invoke(weights,x,ids,prob,m) if weights and not defer else None
 aid=torch.empty_like(ids);aw=torch.empty_like(prob)
 check(lib.split(ids.data_ptr(),prob.data_ptr(),m.data_ptr(),aid.data_ptr(),aw.data_ptr(),ids.numel(),stats[int(not live),l].data_ptr(),backup,stream()))
 return aid,aw,z
