from experiments.long.waves import wave
import hashlib

def signature(t):
    return hashlib.sha256(t.contiguous().cpu().numpy()).hexdigest()

def wave_bench(sizes=(8192,16877,32768),flags=(-1,0,1,2),reps=2,chunk=4096,save='waves'):
    session.prefix=None
    cache.before_prefill()
    m.gather_blocks=0
    m.place(m.prior)
    s=session.encode(generate(session,here,max(sizes)+5,.65,garden=True),'low')
    data=[]
    for n in sizes:
        tokens=s[:n]
        m.reset()
        bi.reserve(m,n+32)
        pr.index.reserve(n+32,0)
        gold=None
        for trial in range(reps):
            for flag in flags[::1 if trial%2==0 else -1]:
                print('wave start',n,trial,flag,flush=True)
                m.reset()
                m.clear_hist()
                cache.before_prefill()
                sync()
                torch.cuda.empty_cache()
                for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
                stride=max(512,((n+4095)//4096)*512)
                cuts={p:{} for p in sorted(set(range(stride,n-1,stride))|{n-1})}
                t0=time.perf_counter()
                def emit(start,h):
                    pr.seed(tokens[start+1:start+1+len(h)],h,start)
                try:
                    for d in (0,1):
                        count=engine.E-min(pair[d].capacity for pair in m.banks.values())
                        scratch=torch.empty((count,2,engine.PER_MATRIX),device=d,dtype=torch.uint8)
                        for pair in m.banks.values():pair[d].prefill_scratch=scratch
                        del scratch
                    if flag<0:
                        for start in range(0,n-1,chunk):
                            h=bp.prefill(m,tokens[start:min(start+chunk,n-1)],snapshots=cuts,return_hidden=True)
                            emit(start,h)
                            del h
                    else:
                        wave(m,tokens[:-1],chunk,cuts,emit,flag)
                    first=m.step(tokens[-1])
                    sync()
                finally:
                    sync()
                    for pair in m.banks.values():
                        for b in pair:b.prefill_scratch=None
                dt=time.perf_counter()-t0
                mem=memory_stats()
                check=dict(logits=signature(m.logits),state=[signature(t) for t in m.state],
                    hist=[signature(t) for t in m.hist.values()],
                    kv=[(signature(t.kv[:n]),signature(t.keys[:n])) for t in m.indices.values()],
                    cuts=[[signature(t) for i in sorted(c) for t in c[i]] for c in cuts.values()],
                    mtp=(signature(pr.index.kv[:n-1]),signature(pr.index.keys[:n-1])))
                if gold is None:gold=check
                bad=[k for k in gold if check[k]!=gold[k]]
                data.append(dict(rows=n,mode=flag,trial=trial,tps=n/dt,first=first,mem=mem,bad=bad,
                    sha256=hashlib.sha256(json.dumps(check).encode()).hexdigest()))
                print('wave',n,flag,trial,round(n/dt,2),first,bad,[x['peak'] for x in mem],flush=True)
                (here/'experiments/long'/(save+'.json')).write_text(json.dumps(data,indent=2))
                del cuts
                assert not bad
    cache.check(True)
    return data

wave_rows=wave_bench()
