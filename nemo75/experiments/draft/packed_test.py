"""Rebind raw and packed data, check all scales, logits, hidden and output IDs."""
run("experiments/profile/swap.py")
from decode.exponents import to_device
import batch.group as group
import shutil

def e8_measure(session):
    m=session.model
    sync()
    torch.cuda.empty_cache()
    memory()
    data=[]
    for i,banks in m.banks.items():
        for b in banks:
            b.raw=b.scales
            b.packed=to_device(b.raw.cpu(),b.rank)
            data.append([i,b.rank,b.raw.numel(),b.packed.numel()])
    print("scale bytes",sum(r[2] for r in data),sum(r[3] for r in data),flush=True)
    stats=[]
    ref={}
    ids=session.encode((here.parent/'docs/HISTORY.md').read_text()*3,'low')
    rawlib=group.library('group75')
    packedlib=group.library('prof/group_pages')
    library=group.library
    for pos,compact in enumerate((False,True,True,False)):
        for pair in m.banks.values():
            for b in pair:b.scales=b.packed if compact else b.raw
        tag='exps'+str(pos)
        shutil.copyfile(STATE/('prof/pages.so' if compact else 'prof/multi256.so'),STATE/('prof/'+tag+'.so'))
        swap(m,session,tag)
        sel=packedlib if compact else rawlib
        group.library=lambda name:sel if name=='group75' else library(name)
        m.place(m.prior)
        torch.cuda.empty_cache()
        for trial in range(2):
            for n in (1337,2048,4095):
                torch.cuda.empty_cache()
                m.residency.before_prefill()
                m.clear_hist()
                m.reset()
                sync()
                t0=time.perf_counter()
                h=bp.prefill(m,ids[:n],groupname='ahead',return_hidden=True)
                first=m.step(ids[n])
                dt=time.perf_counter()-t0
                state=torch.cat([v.flatten().cpu() for v in m.state])
                hist=torch.stack([r.cpu() for r in m.hist.values()])
                values=state,hist,h.cpu(),m.logits.cpu()
                if n not in ref:ref[n]=values
                assert all(torch.equal(x,y) for x,y in zip(values,ref[n])),(n,pos)
                stat=dict(pos=pos,compact=compact,trial=trial,size=n,tps=n/dt,first=first)
                print("E8",pos,compact,trial,n,round(n/dt,2),first,flush=True)
                stats.append(stat)
                del h
        rp=Replay(session,here,4096,limit=512)
        rp.direct=json.loads((here/'experiments/long/load4096.json').read_text())[0]['sha256']
        for j in range(3):
            for cold in (True,False):
                row=rp.once(8192/3584,place=cold)
                row.update(pos=pos,compact=compact,trial=j)
                stats.append(row)
        del rp
        session.prefix=None
        m.residency.check(True)
        (here/'experiments/draft/e8_storage.json').write_text(json.dumps(dict(bytes=data,stats=stats),indent=2))
    group.library=library

e8_measure(session)
