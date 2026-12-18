"""Measure throughput versus temporary storage after switching to elastic decode slots."""
def extra_waves(session,widths=(6144,7168,8192)):
    saved=session.wave_chunk
    states=[]
    size=130560
    text=generate(session,here,size,.65,garden=True)
    ref=json.loads((here/'experiments/long/selector_bench.json').read_text())[0]
    try:
        for i,width in enumerate(widths):
            session.prefix=None
            session.wave_chunk=width
            sync()
            torch.cuda.empty_cache()
            for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
            print('wave capacity',size,width,'start',time.strftime('%T'),flush=True)
            r=session.ask(text,512,reuse=True)
            r.pop('text')
            r.update(signature=signature_of_prefix(session),mem=memory_stats(),width=width,slots=m.resident_average,
                     prefill_tps=round(size*1000/r["ttft_ms"],2))
            r['different']=[k for k in ref['signature'] if r['signature'][k]!=ref['signature'][k]]
            if ref['sha256']!=r['sha256']:r['different'].append('output')
            states.append(r)
            print('large waves',size,width,r['prefill_tps'],r['decode_tps'],r['different'],r['mem'],flush=True)
            (here/'experiments/long/extra_waves.json').write_text(json.dumps(states,indent=2))
            if r['different'] or max(t['peak'] for t in r['mem'])>20200:break
        cache.check(True)
    finally:
        session.wave_chunk=saved
    return states

larger_batches=extra_waves(session)
run("experiments/sparse/workload.py")
