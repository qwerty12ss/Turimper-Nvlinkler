"""Small CPU-only smoke test of prefill wrappers without vLLM imports or timing."""
import sys,json,types
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
sys.path.insert(0,str(Path(__file__).parent))
from trace13 import attach
def dummy(name,**kw):
    obj=types.ModuleType(name)
    vars(obj).update(kw)
    sys.modules[name]=obj
    return obj
class Identity:
    def forward(self,x): return x
class Moe(Identity):pass
class Ple(Identity):pass
class Qsa(Identity):pass
class Gdn:
    prefix='gdn'
    conv_kernel_size=4
    kv_cache=(torch.zeros(2,32,8,dtype=torch.float16),torch.zeros(2,64,16))
    def forward_cuda(self,x):return x
class Layer:
    layer_idx=0
    layer_type='linear_attention'
    linear_attn=Gdn()
    ple=None
    def forward(self,hidden_states,**kw):
        y=self.linear_attn.forward_cuda(hidden_states)
        z=Moe().forward(y)
        return hidden_states,y,z
meta=types.SimpleNamespace(prefill_state_indices=torch.tensor([1]),prefill_has_initial_state=torch.tensor([True]))
ctx=types.SimpleNamespace(attn_metadata={'gdn':meta})
if __name__=='__main__':
    dummy('vllm.forward_context',get_forward_context=lambda:ctx)
    dummy('vllm.model_executor.layers.mamba.mamba_utils',is_conv_state_dim_first=lambda:True)
    dummy('vllm.models.qwen4_exp.nvidia',model=types.SimpleNamespace(Qwen4ExpDecoderLayer=Layer,
        Qwen4ExpSparseMoeBlock=Moe,QwenGatedDeltaNetAttention=Gdn,Qwen4ExpQSAAttention=Qsa,Qwen4ExpPLELayer=Ple))
    dummy('k7_routes',remaining=781)
    torch.cuda.is_current_stream_capturing=lambda:False
    torch.distributed.get_rank=lambda:1
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as p:
        path=Path(p)
        before=Layer.forward
        cleanup=attach(path)
        t=torch.randn((391,8),dtype=torch.float16)
        result=Layer().forward(hidden_states=t,positions=torch.arange(782),hc_sequence_parallel=True)
        assert result[0] is t
        cleanup()
        assert before==Layer.forward and 'forward' not in vars(Moe)
        events=[json.loads(line) for line in (path/'rank1.jsonl').read_text().splitlines()]
        assert all('error' not in e for e in events)
        by_key={e['key']:e for e in events if 'key' in e}
        assert by_key['hidden_in']['shape']==[390,8]
        assert by_key['pre_gdn_conv']['shape']==[32,3]
        assert by_key['pre_gdn_ssm']['sha']==by_key['post_gdn_ssm']['sha']
        print('CPU OK',len(events))
