"""Profile prefill expert demand on separate, public prompt families.
Collect only per-layer counts in the local state directory.
"""
import numpy as np
def documents(session,here):
    base=here.parent
    h=base/'mixed75/h'
    families=[
        sorted(h.glob('h*/README.md')),
        [h/x for x in ('PROFILE.md','README.md','RESULTS.md')]+sorted(h.glob('h*/MEASUREMENTS.md')),
        sorted(base.glob('*.py')),
        sorted(base.glob('*.cu')),
        [base/'docs'/s for s in ('HISTORY.md','TURING.md','LITERATURE.md')],
        [here/f for f in ('engine.py','service.py','batch/session.py','reference.py','bench.py')],
        sorted((here/'batch').glob('*.cu'))+[here/'sm75.cu'],
    ]
    for j,paths in enumerate(families):
        text='\n'.join(p.read_text() for p in paths)
        tokens=session.encode(text,'low')[8:-2]
        n=min(8 if j<4 else 6,len(tokens)//2048)
        assert n>0
        for k,pos in enumerate(np.linspace(0,len(tokens)-2048,n,dtype=int)):
            yield j,k,tokens[pos:pos+2048]

def sample_documents(session):
    import batch.prefill as pf
    old=pf.organize
    rows=[]
    for j,k,tokens in documents(session,here):
        observed=[]
        def record(ids):
            observed.append(ids.to(dtype=torch.int16))
            return old(ids)
        pf.organize=record
        try:
            session.prefix=None
            session.prompt(tokens,False,128)
        finally:pf.organize=old
        assert len(observed)==28
        raw=torch.stack([x.cpu() for x in observed]).numpy()
        freqs=np.stack([np.stack([np.bincount(layer[:n].flatten(),minlength=512) for layer in raw]) for n in (256,512,1024,1337,2047)])
        rows.append((j,k,freqs))
        print('document',j,k,int((freqs[2]>0).sum()),flush=True)
    np.savez_compressed(STATE/'prof/prefill_cal.npz',family=np.array([r[0] for r in rows]),
                        counts=np.stack([r[-1] for r in rows]).astype('int16'),
                        prior=np.array([m.prior[str(i)] for i in m.hist]),layers=np.array(list(m.hist)))
    cache.check(True)

sample_documents(session)
