from pathlib import Path
import torch, csv, random, os, statistics, json
here=Path(__file__).resolve().parent
perf=here.parent.parent
ref=perf/'tp2-H9-final-1215'
rng=random.Random(7410)
ROUNDS=int(os.getenv("MICRO_ROUNDS","13"))
REPEATS=int(os.getenv("MICRO_REPEATS","16"))
def devices():
    if not __debug__: raise RuntimeError("Bench requires Python assertions enabled")
    assert torch.cuda.device_count()==2
    for r in (0,1):
        assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in torch.cuda.get_device_name(r)
    print(torch.__version__,os.getenv('CUDA_VISIBLE_DEVICES'),[torch.cuda.get_device_name(r) for r in [0,1]],flush=True)
def write(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
    tmp.replace(path)
def dump(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def graph(stream,fn,iters):
    with torch.cuda.stream(stream):
        for _ in range(3):fn()
        stream.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            for _ in range(iters):fn()
        for _ in range(4):g.replay()
        stream.synchronize()
        return g
def timing(streams,graphs,labels,inner,rounds=ROUNDS,repeats=REPEATS):
    rows=[]
    order=list(labels)
    for rep in range(rounds):
        rng.shuffle(order)
        for label in order:
            events=[]
            for r,stream in enumerate(streams):
                with torch.cuda.device(r),torch.cuda.stream(stream):
                    g=graphs[r,label]
                    g.replay()
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(repeats):g.replay()
                    end.record()
                    events.append((start,end))
            for r,(start,end) in enumerate(events):
                end.synchronize()
                rows.append(dict(gpu=r+3,variant=label,rep=rep,us=start.elapsed_time(end)*1000/(inner*repeats)))
    return rows
def stats(rows,gpu,label):
    cur={r['rep']:r['us'] for r in rows if r['gpu']==gpu and r['variant']==label}
    base={r['rep']:r['us'] for r in rows if r['gpu']==gpu and r['variant']=='H9'}
    assert set(base)==set(cur)
    delta=[base[i]-cur[i] for i in cur]
    return statistics.median(cur.values()),statistics.median(delta),sum(x>0 for x in delta)/len(delta)
