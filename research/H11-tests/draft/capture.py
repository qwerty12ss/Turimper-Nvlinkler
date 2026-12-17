"""Install minimal DFlash2 training/benchmark capture into a private, stopped H11 test engine only."""
from pathlib import Path
import os, argparse, hashlib
SP = Path('.build/site/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py')
def once(s, key, new):
    assert s.count(key)==1, key
    return s.replace(key,new)
def put(f,s):
    t=f.with_suffix(f.suffix+'.new11')
    assert not t.exists()
    t.write_text(s)
    t.chmod(0o600)
    t.replace(f)  # break hardlinks before writing
def install(e, dest, limit, tag=None):
    assert tag is None or tag.isalnum()
    assert e.name.startswith('tp2-H11-') and e.is_dir(), e
    assert dest.is_relative_to('/dev/shm') and dest.parent==Path('/dev/shm') and dest.name.startswith('h11-')
    assert 20<=limit<=5000
    files=(e/'wide.py',e/SP)
    for f in files:
        assert f.resolve().is_relative_to(e) and f.is_file() and not f.is_symlink() and not f.with_suffix('.pretrace').exists(),f
    old_w,old_s=(f.read_text() for f in files)
    w=once(old_w,'    steps=torch.arange',f'''    global h11rank,h11base,h11folder,h11ids,h11states,h11count
    h11rank=torch.distributed.get_rank()
    h11base=Path({str(dest)!r})
    h11folder=None
    h11count=0
    h11ids=torch.zeros(2016,dtype=torch.int32,device="cuda")
    h11states=torch.zeros((7,2048),dtype=torch.float16,device="cuda")
    steps=torch.arange''')
    s=once(old_s,'            wide.propose(candidate_ids,scores,self.draft_tokens,unary_logits)','''            if wide.h11rank==0:
                wide.h11states.copy_(hidden_states.reshape(7,2048))
            wide.propose(candidate_ids,scores,self.draft_tokens,unary_logits)''')
    w=once(w,'    original_draft.copy_(draft.view(-1))','''    if h11rank==0:
        h11ids[:112].copy_(ids.reshape(-1))
        h11ids[112:1904].view(torch.float32).copy_(scores.reshape(-1))
        h11ids[1904:].view(torch.float32).copy_(unary.reshape(-1))
    original_draft.copy_(draft.view(-1))''')
    w=once(w,'    d7.prepare(request)',f'''    d7.prepare(request)
    global h11folder,h11count
    h11folder=None
    h11count=0
    h11key=Path(__file__).with_name('job').read_text().strip()
    if (d7.updating and d7.stage10==3 and not d7.probe10
        and ({tag is None!r} or h11key.partition('-')[2].startswith({(tag or '')+'_'!r}))):
        assert h11key and '/' not in h11key and not h11key.startswith('.')
        h11folder=h11base/h11key
        h11folder.mkdir(mode=0o700,exist_ok=True)
        assert not (h11folder/f'map{{h11rank}}.i32').exists()
        # Save the two unmodified LM shards once. Synchronized copies invalidate timing.
        weightfile=h11base/f'w{{h11rank}}.f16'
        if not weightfile.is_file():
            assert d7.head_weight.shape==(124160,2048)
            with weightfile.open('xb') as f:
                d7.head_weight.detach().cpu().contiguous().numpy().tofile(f)
        assert weightfile.stat().st_size==124160*2048*2
        print("D11 recording",h11rank,h11key,flush=True)''')
    w=once(w,'    d7.learn(out,count)',f'''    global h11count
    if h11folder is not None and h11count<{limit}:
        assert not torch.cuda.is_current_stream_capturing()
        if h11count%32==0:
            with (h11folder/f'map{{h11rank}}.i32').open("ab") as f:
                d7.chosen.detach().cpu().contiguous().numpy().tofile(f)
        if h11rank==0:
            with (h11folder/'trace.raw').open("ab") as f:
                for a in (h11ids,tree,target,ids,out,count.reshape(-1)[:1].int()):
                    assert a.dtype==torch.int32
                    a.detach().cpu().contiguous().numpy().tofile(f)
            with (h11folder/'hidden.f16').open("ab") as f:
                h11states.detach().cpu().contiguous().numpy().tofile(f)
        h11count+=1
    d7.learn(out,count)''')
    for f,t in zip(files,(w,s)):
        compile(t,str(f),'exec')
    dest.mkdir(mode=0o700,exist_ok=True)
    assert not any(dest.iterdir()) and dest.stat().st_uid==os.getuid() and dest.stat().st_mode&0o077==0
    for f,old,new in zip(files,(old_w,old_s),(w,s)):
        put(f.with_suffix('.pretrace'),old)
        put(f,new)
        print(f,hashlib.sha256(new.encode()).hexdigest()[:16])
def undo(e):
    assert e.name.startswith('tp2-H11-')
    for f in (e/'wide.py',e/SP):
        assert f.resolve().is_relative_to(e) and 'h11' in f.read_text()
        assert f.with_suffix('.pretrace').is_file()
    for f in (e/'wide.py',e/SP):
        f.with_suffix('.pretrace').replace(f)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--tag')
    a.add_argument('--dest',type=Path)
    a.add_argument('--limit',type=int,default=2000)
    a.add_argument('--undo',action='store_true')
    x=a.parse_args()
    if x.undo: undo(x.engine.resolve())
    else: install(x.engine.resolve(), x.dest.resolve(), x.limit, x.tag)

