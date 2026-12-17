"""Install a per-request rank-8 selector update with stable projection pointer."""
from pathlib import Path
import sys
from capture import once,put
e=Path(sys.argv[1]).resolve()
assert e.name.startswith('tp2-H11-')
a=e/'.build/site/vllm/v1/worker/gpu/model_runner.py'
d=e/'d7.py'
for f in (a,d):assert f.resolve().is_relative_to(e) and not f.is_symlink()
if '--undo' in sys.argv:
    for f in (a,d):assert f.with_suffix('.prerank').exists()
    for f in (a,d):f.with_suffix('.prerank').replace(f)
    exit()
s={a:once(a.read_text(),'            qsa10.setup_link()',"""            qsa10.setup_link()
            import d7
            d7.h11_rank_setup(self.speculator.model.model.candidate_selector.hidden_projection.weight)"""),
   d:once(d.read_text(),'    setup10()','''    setup10()
    h11_rank_apply(updating)''')+'''
def h11_rank_setup(w):
    import hashlib
    global h11rankweight,h11orig,h11origid,h11live
    assert w.shape==(256,2048) and w.dtype==torch.float16 and w.is_contiguous()
    h11rankweight=w
    h11orig=w.detach().cpu().contiguous().numpy().copy()
    h11origid=hashlib.sha256(h11orig.tobytes()).hexdigest()
    h11live=h11origid
    print('H11 original selector',h11origid[:16],flush=True)

def h11_rank_apply(enable):
    global h11live
    import hashlib
    from vllm.distributed.parallel_state import get_tp_group
    assert not torch.cuda.is_current_stream_capturing()
    p=root/'rank11.f16'
    data=h11orig
    if enable and p.is_file():
        blob=p.read_bytes()
        assert len(blob)==h11orig.nbytes
        data=np.frombuffer(blob,'<f2').copy().reshape(h11orig.shape)
        assert np.isfinite(data).all()
        delta=np.linalg.norm(data.astype(np.float32)-h11orig.astype(np.float32))
        assert delta<=.2*np.linalg.norm(h11orig.astype(np.float32))
    digest=hashlib.sha256(data.tobytes()).hexdigest()
    tp=get_tp_group()
    vote=torch.tensor(list(bytes.fromhex(digest)),dtype=torch.int32,device='cpu')
    votes=[torch.empty_like(vote) for _ in range(2)]
    torch.distributed.all_gather(votes,vote,group=tp.cpu_group)
    assert torch.equal(votes[0],votes[1])
    if h11live!=digest:
        h11rankweight.data.copy_(torch.from_numpy(data),non_blocking=False)
        assert torch.equal(h11rankweight.detach().cpu().view(torch.int16),torch.from_numpy(data).view(torch.int16))
        h11live=digest
    print('H11 active selector',digest[:16], 'base' if digest==h11origid else 'trained',flush=True)
'''}
for f,k in s.items():
    assert not f.with_suffix('.prerank').exists()
    compile(k,str(f),'exec')
for f,k in s.items():
    put(f.with_suffix('.prerank'),f.read_text())
    put(f,k)

