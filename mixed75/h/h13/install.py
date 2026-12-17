from pathlib import Path
import os,shutil,ast
base=Path(os.environ['er6']);dest=Path(os.environ['X']);src=Path(__file__).parent
assert (dest/'STOP').exists() and dest.name=='tp2-H13-lab-engine-1216'
def patch(file,*chunks):
    s=(base/file).read_text()
    for before,after in chunks:
        assert s.count(before)==1,(file,before,s.count(before))
        s=s.replace(before,after)
    ast.parse(s)
    (dest/file).write_text(s)
patch('rev2/k7_routes.py',
    ('import check_projection','import check_projection\nimport h13'),
    ('    import hcfast\n    hcfast.layout(False)\n    pool.hot.live', '    h13.finish(pool,borrow)\n    pool.hot.live'),
    ('    import hcfast\n    hcfast.layout(False)\n    import k6audit','    h13.start(pool,borrow,remaining,CHUNK,rank)\n    import k6audit'),
    ('    pool.restore(weights=False)\n    borrow.enter()\n    pool.hot.enter()', '    h13.enter(pool,borrow)'),
    ('            pool.hot.end()\n            import hcfast\n            hcfast.layout(True)\n            pool.seed()\n            borrow.blocks = borrow.calls\n            borrow.calls -= 1\n            borrow.end_chunk()', '            h13.handoff(pool,borrow)'))
patch('d7.py',('def prepare(req):','def prepare(req):\n    import apc13;apc13.install()'))
patch('.build/site/vllm/v1/worker/gpu/model_runner.py',
('            logits = self.model_state.compute_sample_logits(sample_hidden_states)','            logits = self.model_state.compute_sample_logits(sample_hidden_states)\n            import h13; h13.observe(logits)'),
('        # Only a full K7 window has an eight-row path.', '        import h13; h13.sampled()\n        # Only a full K7 window has an eight-row path.'),
('            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens','            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n            import h13; h13.drafted()'))
for name in ['h13.py','apc/apc13.py']:shutil.copyfile(src/name,dest/Path(name).name)
for f in ['.build/liboverlap.so','.build/libtransfer.so']:
    assert (dest/f).read_bytes()==(Path((base/'runtime').read_text().strip()).parent/f).read_bytes()
(dest/'runtime').write_text(str(dest/'.build')+'\n')
