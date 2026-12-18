"""Reissue last full-size input, vary expert capacity without recomputing the prompt."""
def residency_at_limit(session,last,capacities=(312,320,328),rounds=2):
    from decode.elastic import resize
    prefix=session.prefix
    assert prefix is not None and len(prefix.ids)==last['cold']['input_tokens']==261376
    saved_auto=session.auto_slots
    saved_slots=m.resident_average
    rows=[]
    try:
        session.auto_slots=None
        for rep in range(rounds):
            for count in capacities[::1 if rep%2==0 else -1]:
                sync()
                torch.cuda.empty_cache()
                free=min(torch.cuda.mem_get_info(d)[0]//2**20 for d in (0,1))
                if free-max(0,count-m.resident_average)*42<750:
                    print("skipping",count,free,flush=True)
                    continue
                resize(m,count)
                sync()
                m.place(m.prefetch_profile)
                for mode in ('reset','repeat'):
                    for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
                    r=session.ask(prefix.request[0],768,reuse=True)
                    assert r['cached']==len(prefix.ids)
                    assert r['sha256']==last['direct']['sha256']
                    r.pop('text')
                    r.update(trial=rep,mode=mode,capacity=count,mem=memory_stats(),stats=cache.check(False))
                    rows.append(r)
                    print('full capacity',rep,count,mode,r['output_tokens'],r['decode_tps'],r['stats'][0],[x['free'] for x in r['mem']],flush=True)
                    (here/'experiments/long/capacity.json').write_text(json.dumps(rows,indent=2))
                cache.check(True)
    finally:
        session.auto_slots=saved_auto
        resize(m,saved_slots)
    return rows

top_capacity=residency_at_limit(session,assorted[-1])
