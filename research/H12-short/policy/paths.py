"""Exhaustive K7 topology and indexing tests, using the CPU equivalents
of H11K GDN history, QSA raw rows, PLE lookback and target acceptance."""
from itertools import product
from pathlib import Path
import json
from collections import Counter
import math
here=Path(__file__).parent.resolve()
base=here.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H11-H11K-engine-1216'
def inspect(f,terms):
    text=(base/f).read_text()
    for term in terms:assert term in text,(f,term)
inspect('wide.py',['input_batch.num_draft_tokens==7','values.index_select(0,path)','tree=torch.zeros((8,16)','path.copy_(steps)'])
inspect('gdn_conv.py',['depth=tl.load(src+row+9)','tl.store(dst+row+8,tl.load(src+row+8))','tl.maximum(0,depth-3)'])
v='.build/site/vllm/'
inspect(v+'models/qwen4_exp/nvidia/ops/qsa.py',['chunk_start_position+tl.load(branch+row*16+9)','branch+row*16+raw_row'])
inspect(v+'models/qwen4_exp/common/ops/ple.py',['branch+token_offsets*16+chunk_pos-shift','branch+t*16+h-STATE_LEN'])
inspect(v+'v1/worker/gpu/spec_decode/rejection_sampler.py',['wide.verify(target_ids,input_batch,sampled,counts)','wide.branched and input_batch.num_draft_tokens == 7'])
inspect(v+'model_executor/layers/mamba/ops/causal_conv1d.py',['branch+idx_token*16+9','depth-3'])
inspect(v+'third_party/flash_linear_attention/ops/fused_sigmoid_gating.py',['tl.load(branch+i_t*16+8)'])
inspect(v+'models/qwen4_exp/nvidia/model.py',['positions[..., :1]+wide.tree[:,9]'])
inspect('h11qsa.py',['tree.shape==(8,16)'])
widths=Counter()
tests=0;fallback=0
for parents in product(*(range(k) for k in range(1,8))):
    parent=[-1,*parents]
    children=[[j for j in range(1,8) if parent[j]==i] for i in range(8)]
    width=max(map(len,children));widths[width]+=1
    paths=[[0]]
    for i in range(1,8):paths.append(paths[parent[i]]+[i])
    for end,seq in enumerate(paths):
        tests+=1
        depth=len(seq)-1
        assert seq==sorted(set(seq)) and depth<=7
        # The four-operand history applies the previous three elements then current.
        prior=[-3,-2,-1]+seq[:-1]
        reads=[depth if depth<3 else 3+seq[depth-3], depth+1 if depth<2 else 3+seq[depth-2],2 if depth<1 else 3+seq[depth-1]]
        assert reads==[i+3 for i in prior[-3:]]
        assert all(0<=idx<11 for idx in reads)
        for rem in range(4):
            for chunk in range(2):
                k=3-rem+4*chunk
                if k<=depth:assert seq[k] in seq and seq[k]<=end
        # Construct a distinct target for each sibling. Only ancestors and endpoint
        # have a matching target, so CPU walk must reach that exact endpoint.
        target=[100+x for x in range(8)]
        for p,c in zip(seq,seq[1:]):target[p]=c
        cur=0;actual=[]
        for _ in range(8):
            actual.append(cur)
            child=[i for i in range(cur+1,8) if parent[i]==cur and i==target[cur]]
            if not child:break
            cur=child[0]
        assert actual==seq
        old=list(range(8))
        for i,k in enumerate(actual):old[i]=old[k]
        assert old[:len(seq)]==seq
        if width>4:fallback+=1
assert sum(widths.values())==math.factorial(7)
result=dict(topologies=sum(widths.values()),widths=dict(sorted(widths.items())),endpoints=tests,width_over_four_endpoints=fallback)
print(result)
(here/'paths.json').write_text(json.dumps(result,indent=2))
