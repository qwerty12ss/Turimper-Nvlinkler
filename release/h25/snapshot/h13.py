"""One-request timing of the SM75 handoff. No added sync in normal timed path."""
import os,time,json,torch,sys
from pathlib import Path
root=Path(__file__).parent
mode=0
rank=-1
pending=-1
verify=False
active=False
trace=False
events={}
first=None
plugin=None
def mark(key):
    if trace and key not in events:
        ev=torch.cuda.Event(enable_timing=True)
        ev.record()
        events[key]=(ev,time.monotonic_ns())
def start(p,b,n,c,r):
    global mode,rank,trace,verify,events,first,pending,rec,plugin,active
    import hcfast
    cfg=json.loads((root/'mode13').read_text())
    mode=int(cfg['mode']);trace=cfg.get('trace',True);verify=cfg.get('verify',False)
    assert 0<=mode<=4
    active=True;events={};pending=-1;rank=r
    rec=dict(mode=mode,verify=verify,uncached=n,name=cfg.get('name',''),generation=cfg.get('generation',0))
    marker=root/'.apc13-current'
    first=Path(marker.read_text().strip()) if marker.is_file() else (Path(cfg['audit']) if cfg.get('audit') else None)
    if mode>=1 and 'resident13' not in sys.modules:
        import resident13
    if mode>=3 and plugin is None:
        import h13hc
        plugin=h13hc
    if cfg.get('fast_plan') and mode:
        import resident13,plan13
        plan13.install(resident13)
    rec['fast_plan']=bool(getattr(getattr(sys.modules.get('resident13'),'_plan',None),'_fast13',False))
    if not getattr(p,'_numa_seen',False):
        import numa13
        numa13.snapshot(p,b,r,root)
        p._numa_seen=True
    rec['worker_epoch_ns']=time.time_ns()
    mark('begin')
    if plugin is not None:rec['keep']=plugin.begin(p,b,mode,n,c)
    else:hcfast.layout(False)
    mark('hc_start_done')
def enter(p,b):
    import boot14
    mark('before_prepare')
    if boot14.enter(p,b,mark,rec,verify):
        rec['reuse']=True
        mark('prepared')
        return
    if mode or 'resident13' in sys.modules:
        import resident13
        rec['reuse']=bool(resident13.begin(p,b,mode,verify,mark))
    else:
        p.restore(weights=False);mark('restore')
        b.enter();mark('layer0')
        p.hot.enter()
    mark('prepared')
def handoff(p,b):
    global pending
    import hcfast
    mark('last_chunk')
    if getattr(p,'_quick14',False):
        import boot14
        boot14.handoff(p,b,mark,rec,verify)
        mark('handoff')
        pending=0
        return
    if mode or 'resident13' in sys.modules:
        import resident13 as rs
        end=lambda:rs.end(p)
        seed=lambda:rs.seed(p)
    else:
        end=p.hot.end;seed=p.seed
    b.blocks=b.calls;b.calls-=1
    if mode>=3:
        plugin.handoff(p,b,end,seed,mark)
    else:
        end();mark('hot_end')
        hcfast.layout(True);mark('pack')
        seed();mark('seed')
        b.end_chunk();mark('head')
    mark('handoff')
    pending=0
def observe(logits):
    if pending!=0:return
    mark('logits')
    if first is not None and rank==0:
        import numpy as np
        np.save(first/'first.npy',logits.detach().cpu().contiguous().numpy())
def sampled():
    global pending
    if pending==0:mark('first_id');pending=1
    elif pending==1:mark('verified');pending=2
def drafted():
    if pending==1:mark('proposed')
def finish(p,b):
    global active,pending
    if not active:return
    import hcfast
    import boot14
    boot14.finish(p,b,rec)
    mark('end')
    if plugin is not None:plugin.finish(p,b,mode,pending)
    else:hcfast.layout(False)
    mark('unpack')
    if trace:
        events['unpack'][0].synchronize()
        rec['unpack_sync_epoch_ns']=time.time_ns()
        rec['ms']={k:round(events['begin'][0].elapsed_time(e),4) for k,(e,t) in events.items()}
        rec['cpu']={k:round((t-events['begin'][1])/1e6,4) for k,(e,t) in events.items()}
        rec['freeMiB']=int(torch.cuda.mem_get_info()[0]/2**20)
        with (root/f'time13-{rank}.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    active=False;pending=-1
