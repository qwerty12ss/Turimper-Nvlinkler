"""Apply to our isolated H18 NVLink copy only, prepared by lab/prepare.sh."""
from pathlib import Path
import shutil,json,ast
base=Path(__file__).resolve().parents[1]
dst=base.parent/'qwen4-35b-sm75-tp2-20261204/performance/tp2-qnv2-1217'
assert (dst/'STOP').exists() and dst.name=='tp2-qnv2-1217'
assert (dst/'exact.so').exists()
def patch(file,edits):
 p=dst/file
 assert p.resolve().is_relative_to(dst.resolve()) and p.stat().st_nlink==1
 t=p.read_text()
 for a,b in edits:
  assert t.count(a)==1,(a,t.count(a))
  t=t.replace(a,b)
 ast.parse(t);p.write_text(t)
idx='.build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py'
patch(idx,[
('''        if torch.cuda.is_current_stream_capturing():
            import h11qsa
            h11qsa.score(q,k_cache,page_table,visible_blocks,z''','''        import exact_adapter as qa
        if qa.eligible(q,k_cache,page_table,visible_blocks,z,part,w,tp.rank_in_group,wide):
            qa.apply(q,k_cache,page_table,visible_blocks,z,part,w,tp.rank_in_group,wide)
            qsa10.merge(tp,part,block_indices)
            return
        if torch.cuda.is_current_stream_capturing():
            import h11qsa
            h11qsa.score(q,k_cache,page_table,visible_blocks,z'''),
('''    if h11_b:
        import h11qsa''','''    if h11_b:
        import exact_adapter as qa
        if qa.eligible(q,k_cache,page_table,visible_blocks,logits,block_indices,wide.prepared,-1,wide):
            qa.apply(q,k_cache,page_table,visible_blocks,logits,block_indices,wide.prepared,-1,wide)
            wide.prepared=None
            return
        import h11qsa''')])
shutil.copy2(base/'lab/exact_adapter.py',dst/'exact_adapter.py')

patch('addr75.py',[('    rc=dll.prepare24(','''    if workspace is not None:
        import exact_adapter
        if exact_adapter.prepare(args,workspace):return
    rc=dll.prepare24(''')])
