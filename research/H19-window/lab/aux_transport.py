"""Install ONLY inside the private non-peer clone. Rebuild from immutable H18."""
import os
from pathlib import Path
src=Path(os.environ['B'])
dst=Path(os.environ['X'])
assert dst.name=='tp2-window19-aux-1216' and (dst/'STOP').exists() and src.name=='tp2-window-1216'
def write(name,s):
 compile(s,name,'exec')
 assert (dst/name).resolve().is_relative_to(dst.resolve())
 (dst/name).write_text(s)
def patch(f,ops):
 s=(src/f).read_text()
 for a,b in ops:
  assert s.count(a)==1,(f,a)
  s=s.replace(a,b)
 write(f,s)
patch('serve.py',[('18765','18776'),('18,19,20,21,22,23,24,25/27,28,29,30,31,32,33,34','0,1,2,3,4,5,6,7/18,19,20,21,22,23,24,25'),
 ('"--cpunodebind=1","--preferred=1"','"--cpunodebind=0,1","--interleave=0,1"'),
 ('cmd += ["--enable-auto-tool-choice"','''env.update(NCCL_P2P_DISABLE='1',NCCL_SHM_DISABLE='0',NCCL_CUMEM_HOST_ENABLE='0',
           NCCL_IB_DISABLE='1',NCCL_SOCKET_IFNAME='lo',NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,GRAPH,SHM',
           VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC='0')
assert env['CUDA_VISIBLE_DEVICES']==os.environ['AUX_DEVICES']
cmd += ["--disable-custom-all-reduce","--enable-auto-tool-choice"''')])
g=(src/'graph14.py').read_text()
g=g[:g.index('        local=sym.empty')] + '''        local=torch.empty((8,5120),device=torch.device('cuda',torch.cuda.current_device()),dtype=torch.float16)
        handle=get_tp_group()
        rank=handle.rank_in_group
        assert rank in (0,1)
''' +g[g.index('def report'):]
g=g[:g.index('    handle.barrier()')]+'''    return handle.all_gather(local,dim=1)
'''
write('graph14.py',g)
s=(src/'qsa10.py').read_text()
s=s[:s.index('        self.pair=sym.empty')]+'''        self.pair=torch.empty((2,8,512),dtype=torch.int64,device=torch.device('cuda',torch.cuda.current_device()))
        self.buf=self.pair[0]
        self.local=tuple(self.pair.unbind(0))
    def merge(self,out,mode):
        from vllm.distributed.parallel_state import get_tp_group
        pair=get_tp_group().all_gather(self.buf,dim=0).view(2,8,512)
        mark(3)
        join(self.buf,pair[1-self.rank],out,mode)

'''+s[s.index('def setup_link'):].replace('_h11_db=h11qsa.DoubleBuffer(_link.pair,_link.handle,_link.rank,None)','_h11_db=_link;_h11_db.buf=_link.pair[0]').replace('        _h11_db.handle.barrier(channel=slot)\n        join(part,_h11_db.peer[slot],out,1)','        pair=tp.all_gather(part,dim=0).view(2,8,512)\n        join(part,pair[1-_h11_db.rank],out,1)').replace('10 publish barriers, 2 slots','10 SHM gathers, 2 slots').replace('TP2 symmetric buffers','TP2 SHM buffers')
write('qsa10.py',s)
m='.build/site/vllm/models/qwen4_exp/nvidia/model.py'
s=(src/m).read_text()
for f,op in [('_prefill_hc_gather','sp_all_gather'),('_prefill_hc_reduce_scatter','sp_reduce_scatter')]:
 start=s.index('\n',s.index('def '+f+'('))+1
 end=s.index('\n\n',s.index('    return ',s.index('    from torch.distributed import _symmetric_memory',start)))
 s=s[:start]+f'    return {op}(x)'+s[end:]
s=s[:s.index('            if (\n                self.use_hc_prefill_only\n                and block_input.shape[0] >= 768')]+'''            block_input = sp_all_gather(block_input)[:num_tokens]
'''+s[s.index('        if dflash_aux_states is not None:',s.index('fused_all_gather_matmul')):]
write(m,s)
patch('gate.py',[('import GPUS,MINING_SOCKET','import MINING_SOCKET'),('def ram():','''GPUS=os.environ['AUX_DEVICES'].split(',')
assert os.environ['CUDA_VISIBLE_DEVICES']==','.join(GPUS) and [x[:12] for x in GPUS]==['GPU-e8f75ef9','GPU-adec5c5a']
def ram():'''),("1800,exclusive_ram=False","20,exclusive_ram=False"),(" if Path(MINING_SOCKET).is_socket():stack.enter_context(mining_pause(GPUS))","")])
patch('active14.py',[('link14=cfg.get("name","").startswith("links14")','link14=cfg.get("trace_aux",False)')])
