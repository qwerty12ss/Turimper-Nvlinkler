"""Apply to our isolated H19 copy only, prepared by lab/prepare.sh."""
from pathlib import Path
import shutil,json,ast
base=Path(__file__).resolve().parents[1]
dst=base.parent/'qwen4-35b-sm75-tp2-20261204/performance/tp2-qexact-1216'
assert (dst/'STOP').exists() and dst.name=='tp2-qexact-1216'
assert (dst/'inject.py').exists()
def patch(file,edits):
 p=dst/file
 assert p.resolve().is_relative_to(dst.resolve()) and p.stat().st_nlink==1
 t=p.read_text()
 for a,b in edits:
  assert t.count(a)==1,(a,t.count(a))
  t=t.replace(a,b)
 ast.parse(t);p.write_text(t)
shutil.copy2(base/'build/exact.so',dst/'exact.so')
# Use identical base arms outside QSA. U/V are instrumented; B/S run H19; b/s run the new selector.
cfg=json.loads((dst/'window18.json').read_text())
cfg['a']=cfg['d']=cfg['b']
(dst/'window18.json').write_text(json.dumps(cfg))
patch('gdn_conv.py',[("opt=window18.arm in ('b','s')","opt=False")])
patch('wide.py',[('if globals().get("graph14_key") in ("b","s"):', 'if False:')])
patch('hcfast.py',[("if (want_packed and getattr(wide,'graph14_key','A') in ('b','s')) or (not want_packed and hc19.packed):","if not want_packed and hc19.packed:")])
patch('graph14.py',[('if key in ("B","S"):', 'if key in ("U","V"):')])
patch('inject.py',[("if win.arm not in ('B','S')", "if win.arm not in ('U','V')")])
patch('h11qsa.py',[("move=window18.arm in ('b','s')","move=window18.arm in ('B','S')")])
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
