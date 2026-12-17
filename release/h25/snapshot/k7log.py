from pathlib import Path
import json,torch
dest=last=None
def start():
    global dest,last
    cfg=json.loads(Path(__file__).with_name('active7.json').read_text())
    dest=Path(cfg['path']) if cfg.get('audit',False) else None
    last=None
    if dest:assert dest.is_dir() and dest.is_relative_to('/dev/shm')
def take(logits,first):
    global last
    if dest is None:return
    assert logits.shape==(8,124160) and logits.dtype==torch.float16 and first in (0,124160)
    assert not torch.cuda.is_current_stream_capturing()
    last=(logits,first//124160)
def emit(path,count):
    global last
    if dest is None:return
    logits,rank=last;last=None
    n=int(count.reshape(-1)[0].item())
    assert 1<=n<=8
    with (dest/f'{rank}.raw').open('ab') as fp:
        logits.index_select(0,path[:n]).detach().cpu().contiguous().numpy().tofile(fp)
    with (dest/f'{rank}.lengths').open('ab') as fp:fp.write(bytes([n]))
