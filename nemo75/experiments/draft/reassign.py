"""A/B different per-layer allocations without moving dense weights or recapturing graphs."""
from contextlib import contextmanager
import types
from decode.elastic import resize
from collections import defaultdict

@contextmanager
def layout(m,method):
    sync()
    cache=m.residency
    count=m.resident_average
    plans=json.loads((here/'experiments/draft/budget.json').read_text())
    target=next(z['slots'] for z in plans if z['average']==count and z['method']==method)
    original={i:b[0].capacity for i,b in m.banks.items()}
    storage={}
    for d in (0,1):
        pool=[bank.at(k) for pair in m.banks.values() for bank in [pair[d]] for k in range(bank.capacity)]
        assert len(pool)==sum(target)==len({t.data_ptr() for t in pool})
        pos=0
        for i,k in zip(m.hist,target,strict=True):
            bank=m.banks[i][d]
            storage[i,d]=bank.addresses.clone(),bank.allocation_min
            bank.sections=pool[pos:pos+k]
            bank.at=types.MethodType(lambda self,j:self.sections[j],bank)
            bank.addresses[:k].copy_(torch.tensor([x.data_ptr() for x in bank.sections],dtype=torch.int64))
            bank.addresses[k:].zero_()
            bank.capacity=k
            bank.allocation_min=min(target)
            pos+=k
    cache.before_prefill()
    m.place(m.prior)
    cache.check(True)
    try:yield
    finally:
        sync()
        for i,pair in m.banks.items():
            for d,bank in enumerate(pair):
                del bank.at,bank.sections
                t,bank.allocation_min=storage[i,d]
                bank.addresses.copy_(t)
                bank.capacity=original[i]
        cache.before_prefill()
        m.place(m.prior)
        torch.cuda.empty_cache()

def compare_budget(m,session,methods=('2.0','cost','both','stall'),reps=2,limit=384):
    rows=[]
    ref={}
    texts={i:fixed_input(session,here,i,3840) for i in range(8)}
    for trial in range(reps):
        for method in methods[::1 if trial%2==0 else -1]:
            with layout(m,method):
                session.ask(texts[0],32)
                for i,text in texts.items():
                    m.place(m.prior)
                    session.prefix=None
                    result=session.ask(text,limit,reuse=True)
                    result.pop("text")
                    assert result['sha256']==ref.setdefault(i,result['sha256'])
                    assert not result['cached']
                    result.update(trial=trial,id=i,method=method,stats=cache.check(False),
                                  prefill_tps=round(3840000/result['ttft_ms'],2))
                    print('layout',method,trial,i,round(result['prefill_tps']),result['decode_tps'],result['stats'][0],flush=True)
                    rows.append(result)
                    (here/'experiments/draft/reassign.json').write_text(json.dumps(rows,indent=2))
                cache.check(True)
    return rows
