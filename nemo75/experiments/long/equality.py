"""Measure state differences before first generation, without assuming the final text is decisive."""
from contextlib import contextmanager

@contextmanager
def min_width(n):
    mat=torch.mm
    def wider(x,w,*args,**kw):
        if len(x)>=n or not x.is_cuda:return mat(x,w,*args,**kw)
        scratch=x.new_zeros((n,x.shape[1]))
        scratch[:len(x)].copy_(x)
        return mat(scratch,w,*args,**kw)[:len(x)]
    torch.mm=wider
    try:yield
    finally:torch.mm=mat

def capture_cpu(m,n):
    sync()
    return dict(logits=m.logits.cpu(),
                state=torch.cat([t.flatten().cpu() for t in m.state]),
                kv=torch.cat([x.kv[:n].cpu().flatten() for x in m.indices.values()]),
                index=torch.cat([x.keys[:n].cpu().flatten() for x in m.indices.values()]))

def run_equivalence(tag='equality',sizes=((3839,4),(4095,4),(2047,4),(1336,4),(3583,73),(3583,512)),configs=(0,16,128,512)):
    rows=[]
    tokens=session.encode(fixed_input(session,here,4,5000),'low')
    session.prefix=None
    for start,append in sizes:
        original=tokens[:start]+[session.tok.instruct_tokenizer.END_INST]
        tokens2=tokens[:start+append]+[session.tok.instruct_tokenizer.END_INST]
        session.prefix=None
        session.prompt(tokens2,False,128)
        gold=capture_cpu(m,len(tokens2))
        session.prompt(original,True,128)
        save=session.prefix
        first=save.states[start]
        sync()
        before={i:(x.kv[:start].cpu(),x.keys[:start].cpu()) for i,x in m.indices.items()}
        unchanged=all(torch.equal(before[i][0],gold['kv'].view(-1,len(tokens2),512)[j,:start]) for j,i in enumerate(m.indices))
        for mode in (-1,*configs):
            session.prefix=save
            cache.before_prefill()
            sync()
            t0=time.perf_counter()
            if mode==-1:
                session.prompt(tokens2,True,128)
            else:
                session.restore(first,start)
                with min_width(mode):
                    bp.prefill(m,tokens2[start:-1],groupname='divide')
                    m.step(tokens2[-1])
            sync()
            elapsed=(time.perf_counter()-t0)*1000
            test=capture_cpu(m,len(tokens2))
            result={k:int((v!=test[k]).sum()) for k,v in gold.items()}
            row=dict(start=start,append=append,mode=mode,unchanged=unchanged,elapsed_ms=round(elapsed,3),max_error=round(float((gold['logits']-test['logits']).abs().max()),8),**result)
            print('tail',start,append,mode,unchanged,round(elapsed),list(result.values()),flush=True)
            rows.append(row)
            (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(rows,indent=2))
        del save,before,gold,test
    session.prefix=None
    cache.check(True)
    return rows
equality=run_equivalence()
try:
    torch.backends.cuda.preferred_blas_library('cublaslt')
    cuda_mm.allow_fp16_reduced_precision_reduction=(False,False)
    print('begin stable tail',flush=True)
    stable_equality=run_equivalence('stable_equality',configs=(0,16,128),sizes=((3839,4),(4095,4),(2047,4),(1336,4),(3583,73),(3583,512),(3839,1)))
finally:
    cuda_mm.allow_fp16_reduced_precision_reduction=previous
    torch.backends.cuda.preferred_blas_library(prior_backend)
