from pathlib import Path
import os
eng=Path(os.environ['eng'])
src=Path(os.environ['es'])
assert eng.name.startswith('tp2-H11-tests-') and (eng/'STOP').exists()
def patch(rel,x,y):
    s=(src/rel).read_text()
    assert s.count(x)==1
    s=s.replace(x,y)
    compile(s,rel,'exec')
    f=eng/rel
    a=f.with_suffix('.h11')
    a.write_text(s)
    a.replace(f)
patch('.build/site/vllm/models/qwen4_exp/common/ops/ple.py',"""    gated = torch.empty_like(hidden)
    normed = torch.empty_like(hidden)""","""    tmp = None
    if num_tokens>8 and not torch.cuda.is_current_stream_capturing():
        import k7_routes
        b=k7_routes.borrow
        if b is not None and b.active and torch.cuda.current_stream().cuda_stream==b.stream:
            assert hidden.dtype==torch.float16 and hidden.nbytes<=72*1024**2
            # Reserve 2x72 MiB immediately below the existing disjoint 101 MiB.
            tmp=b.head.view(-1)[240*524288:384*524288]
            if not b.extra.get('ple',0) and b.calls==0:print("H11 PLE scratch",hidden.nbytes,flush=True)
            b.extra['ple']=b.extra.get('ple',0)+1
    if tmp is None:
        gated = torch.empty_like(hidden)
        normed = torch.empty_like(hidden)
    else:
        gated=tmp[:hidden.numel()].view_as(hidden)
        normed=tmp[72*524288:72*524288+hidden.numel()].view_as(hidden)""")
patch("borrow.py","self.slice=self.head.view(-1)[self.begin//2:];self.back=self.pin.view(-1)[self.begin//2:]","self.slice=self.head.view(-1)[240*524288:];self.back=self.pin.view(-1)[240*524288:]")
