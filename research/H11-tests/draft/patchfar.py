from pathlib import Path
import sys
from capture import once,put
e=Path(sys.argv[1]).resolve()
assert e.name.startswith('tp2-H11-')
root=Path(__file__).parent
v=e/'.build/site/vllm'
a=v/'v1/worker/gpu/model_runner.py'
b=v/'v1/attention/backends/triton_attn.py'
c=v/'v1/attention/ops/triton_unified_attention.py'
d=v/'models/qwen4_exp/nvidia/ops/qsa_indexer.py'
g=v/'model_executor/models/qwen3_dflash.py'
h=e/'d7.py'
w=e/'wide.py'
files=[a,b,c,d,g,h,w]
assert all(f.resolve().is_relative_to(e) and not f.is_symlink() for f in files)
if '--undo' in sys.argv:
    assert all(f.with_suffix('.prefar').is_file() for f in files)
    for f in files:f.with_suffix('.prefar').replace(f)
    for n in ('far11.mode','far11.py','libfar11.so'):(e/n).unlink()
    exit()
assert all(f.is_file() and not f.with_suffix('.prefar').exists() for f in files)
assert not any((e/n).exists() for n in ('far11.mode','far11.py','libfar11.so'))
s={f:f.read_text() for f in files}
def patch(f,old,new):s[f]=once(s[f],old,new)
patch(a,'            qsa10.setup_link()','''            qsa10.setup_link()
            import far11
            far11.setup(self.speculator.model.model)''')
patch(w,'    d7.prepare(request)','''    d7.prepare(request)
    import far11
    far11.reset(request)''')
patch(h,'    report10()','''    report10()
    import far11
    far11.report()''')
patch(d,'        qsa10.merge(tp,part,block_indices)','''        qsa10.merge(tp,part,block_indices)
        import far11
        far11.capture(block_indices)''')
patch(d,'            reset75.fast(logits,visible_blocks,block_indices,w)','''            reset75.fast(logits,visible_blocks,block_indices,w)
            import far11
            far11.capture(block_indices)''')
patch(g,'        self._apply_context_rope(all_k_normed, context_positions)','''        if context_slot_mapping is not None:
            import far11
            far11.save(all_k_normed,all_v,context_positions)
        self._apply_context_rope(all_k_normed, context_positions)''')
patch(b,'        unified_attention(\n            q=query[:num_actual_tokens],','''        import far11
        unified_attention(
            far11_views=far11.views(layer,key_cache,seqused_k),
            q=query[:num_actual_tokens],''')
patch(c,'    mm_prefix_clamp_sliding_window: bool = False,\n):','''    mm_prefix_clamp_sliding_window: bool = False,
    far11_views=None,
):''')
patch(c,'    key_cache_ptr,\n    value_cache_ptr,\n    sink_ptr,','''    key_cache_ptr,
    value_cache_ptr,
    far11_bank,
    far11_state,
    ENABLE_FAR11: tl.constexpr,
    sink_ptr,''')
patch(c,'        key_cache_ptr=k,\n        value_cache_ptr=v,','''        key_cache_ptr=k,
        value_cache_ptr=v,
        far11_bank=far11_views[0] if far11_views is not None else k,
        far11_state=far11_views[1] if far11_views is not None else seqused_k,
        ENABLE_FAR11=far11_views is not None,''')
patch(c,'        K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)','''        if ENABLE_FAR11:
            # Logical overlay only. Neither the attention masks nor any K/V cache
            # or prefix-cache blocks are modified. K is pre-rotated for its slot.
            far11_offset = seq_offset - (context_len - 2047)
            far11_active = (far11_offset >= 0) & (far11_offset < tl.load(far11_state + 536))
            far11_base = tl.where(far11_active, far11_offset * 256, 0)
            far11_k = tl.load(far11_bank + far11_base[None, :] + offs_d[:, None], mask=far11_active[None, :], other=0.)
            far11_v = tl.load(far11_bank + far11_base[:, None] + 128 + offs_d[None, :], mask=far11_active[:, None], other=0.)
            K_load = tl.where(far11_active[None, :], far11_k, K_load)
            V_load = tl.where(far11_active[:, None], far11_v, V_load)
        K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)''')
for f in s:compile(s[f],str(f),'exec')
for n in ('far11.py','libfar11.so'):(e/n).write_bytes((root/n).read_bytes())
put(e/'far11.mode','0\n')
for f in files:
    put(f.with_suffix('.prefar'),f.read_text())
    put(f,s[f])
    print(f.name)

