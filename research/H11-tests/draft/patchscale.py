"""Install fused post-AllGather ops in SM75 DFlash2, preserving the original collective."""
from pathlib import Path
from capture import put, once
import sys
e=Path(sys.argv[1]).resolve(); d=e/'d7.py'
f=e/'.build/site/vllm/model_executor/models/dflash2_sm75.py'
assert e.name.startswith('tp2-H11-')
for a in (d,f): assert not a.is_symlink() and a.resolve().is_relative_to(e)
if '--undo' in sys.argv:
    assert f.with_suffix('.prescale').exists()
    for a in (f,d):
        if a.with_suffix('.prescale').exists():a.with_suffix('.prescale').replace(a)
    for n in ('scale11.py','libscale11.so'):(e/n).unlink()
    exit()
t=int(sys.argv[2]);audit='--audit' in sys.argv
assert t in (64,128,256)
text=once(f.read_text(),'    shared_scales = gathered_scales.view(tp_size, -1).amax(dim=0)',f'''    if (tp_size==2 and payload.shape==(8,3072) and scales.shape==(8,)
            and payload.is_cuda and payload.is_contiguous() and gathered_scales.is_contiguous()
            and scales.is_contiguous() and payload.dtype==torch.float16 and scales.dtype==torch.float32):
        import scale11
        return scale11.fused(payload,scales,gathered_scales,{t},{audit})
    shared_scales = gathered_scales.view(tp_size, -1).amax(dim=0)''')
data={f:text}
if audit:
    text=once(d.read_text(),'    setup10()','''    setup10()
    import scale11
    scale11.reset()''')
    data[d]=once(text,'    report10()','''    report10()
    import scale11
    scale11.report()''')
for path,text in data.items():
    compile(text,str(path),'exec')
    assert not path.with_suffix('.prescale').exists()
for n in ('scale11.py','libscale11.so'):
    assert not (e/n).exists()
    (e/n).write_bytes((Path(__file__).parent/n).read_bytes())
for path,text in data.items():
    put(path.with_suffix('.prescale'),path.read_text())
    put(path,text)

