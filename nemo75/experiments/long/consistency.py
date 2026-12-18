"""Cold/append/edit equivalence, including internal state, on the actual model."""
import hashlib
from experiments.long.needle import generate

def signature_of_prefix(session):
    head=session.prefix
    m=session.model
    n=len(head.ids)
    draft=session.spec.draft
    def digest(seq):
        h=hashlib.sha256()
        for value in seq:
            cpu=value.contiguous().cpu()
            h.update(memoryview(cpu.numpy()).cast('B'))
        return h.hexdigest()
    return dict(ids=digest([torch.tensor(head.ids,dtype=torch.int32)]),
                logits=digest([head.logits]),
                gdp=digest(t for i in sorted(head.states[n]) for t in head.states[n][i]),
                kv=digest(idx.kv[:n] for idx in m.indices.values()),
                keys=digest(idx.keys[:n] for idx in m.indices.values()),
                draft=digest([draft.index.kv[:n-1],draft.index.keys[:n-1]]))

def continuity(session,tag,size=261632,reserve=512,control=True):
    full=generate(session,here,size,.65,garden=True)
    append=full+' Только одно слово.'
    edit=append.replace('растёт барбарис.','растёт ландыш.')
    assert edit!=append
    m=session.model
    rows={}
    sequence=[('cold',full,None),('exact',full,'cold'),('direct',full,'cold'),
              ('extend',append,None),('repeat_extend',append,'extend'),('edit',edit,None),
              ('repeat_edit',edit,'edit'),('fresh_extend',append,'extend'),('fresh_edit',edit,'edit')]
    for mode,text,ref in sequence:
        if not control and mode in ('direct','fresh_edit'):continue
        if mode=='cold' or mode.startswith('fresh'):
            session.prefix=None
            m.place(getattr(m,'prefetch_profile',m.prior))
        limit=reserve if text==full else reserve-16
        for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
        print("check",tag,mode,time.strftime('%T'),flush=True)
        if mode=="direct":session.decode=Session.decode.__get__(session)
        try:
            r=session.ask(text,limit,reuse=True)
        finally:
            if mode=="direct":del session.decode
        r.update(mem=memory_stats(),stats=m.residency.check(),
                 correct=('ландыш' if text==edit else 'барбарис') in r['text'].lower(),
                 prefill_tps=round((r["input_tokens"]-r["cached"])*1000/r["ttft_ms"],3),
                 slots=m.resident_average,kv_capacity=m.indices[5].limit)
        r['signature']=signature_of_prefix(session)
        r['different']=[]
        if ref:
            previous=rows[ref]
            for k,value in r['signature'].items():
                if value!=previous['signature'][k]:r['different'].append(k)
            if r['sha256']!=previous['sha256']:r['different'].append('output')
        rows[mode]=r
        (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        print('continuity',tag,mode,r['input_tokens'],r['cached'],r['ttft_ms'],r['prefill_tps'],r['output_tokens'],r['decode_tps'],r['sha256'][:7],r['correct'],r['different'],flush=True)
        if mode in ('extend','edit'):assert 0<r['cached']<r['input_tokens']
        if mode.startswith('fresh') or mode=='cold':assert not r['cached']
        if ref and not mode.startswith('fresh'):assert r['cached']==r['input_tokens']
    m.residency.check(True)
    return rows

def elastic_cycles(session,tag,sizes=(1337,2048,3840,4096,1024,1337,3840,2048,1337),reps=2):
    rows=[]
    ref={}
    texts={n:fixed_input(session,here,4,n) for n in sorted(set(sizes))}
    for rep in range(reps):
        for size in sizes:
            text=texts[size]
            session.prefix=None
            for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
            before=m.resident_average
            r=session.ask(text,128,reuse=True)
            r.pop('text')
            r.update(trial=rep,previous=before,slots=m.resident_average,mem=memory_stats(),stats=cache.check(False),
                     prefill_tps=round(size*1000/r['ttft_ms'],2))
            assert r['sha256']==ref.setdefault(size,r['sha256'])
            rows.append(r)
            (here/'experiments/profile'/(tag+'.json')).write_text(json.dumps(rows,indent=2))
            print('tiers',rep,before,m.resident_average,size,r['prefill_tps'],r['decode_tps'],[d['peak'] for d in r['mem']],flush=True)
    cache.check(True)
    return rows
