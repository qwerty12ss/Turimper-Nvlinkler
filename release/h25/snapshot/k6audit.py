"""Log a deterministic sample of verifier logits with each tree on demand."""
import os,torch
from pathlib import Path
where=None
step=0
def start():
    global where,step
    where=None
    step=0
    import wide
    wide.activate(Path(__file__).with_name('which6').read_text().strip())
    f=Path(__file__).with_name('audit_path')
    if f.is_file() and (s:=f.read_text().strip()):
        where=Path(s)
        assert where.is_dir() and where.is_relative_to('/dev/shm')
def take(logits,first):
    global step
    if where is None:return
    import wide
    step+=1
    if step%4!=1 or step>4096:return
    assert logits.shape==(8,124160) and logits.dtype==torch.float16 and first in (0,124160)
    assert not torch.cuda.is_current_stream_capturing()
    base=where/str(first//124160)
    with open(str(base)+'.raw','ab') as f:logits.detach().cpu().numpy().tofile(f)
    with open(str(base)+'.tree','ab') as f:wide.tree.detach().cpu().numpy().tofile(f)
