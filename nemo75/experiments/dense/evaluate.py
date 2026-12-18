"""A/B the representation changes on all six billion dense parameters."""
from statistics import median
import hashlib

def signature_v(v,width):
    h=hashlib.sha256()
    for x in (v.logits,v.hidden):
        h.update(x[:width].cpu().numpy().tobytes())
    return h.hexdigest()

def timed_graphs(m,session,configs,tag='check13'):
    ref={}
    report=[]
    path=here/'experiments/dense'/(tag+'.json')
    texts={n:fixed_input(session,here,4,n) for n in (1337,3840)}
    for index,flags in enumerate(configs):
        session.prefix=None
        change(320)
        rewrite(m,flags)
        print('begin verification',index,flags,flush=True)
        for size,text in texts.items():
            session.prefix=None
            r=session.ask(text,1,reuse=True)
            sig=signature_of_prefix(session)
            assert ref.setdefault(size,sig)==sig,(size,flags,sig)
            print('dense input',flags,size,r['ttft_ms'],flush=True)
        p=session.spec.draft
        v=session.spec.verifier
        token=session.prefix.first
        p.suggest(token,0,2)
        tokens=v.tokens.tolist()
        sig=ref.setdefault('tokens',tokens)
        assert tokens==sig
        for variant in ([0,1] if flags else [0]):
            m.lib.schedule(variant)
            for width in (2,3):
                v.tokens.copy_(torch.tensor(tokens,dtype=torch.int32))
                sync()
                for _ in range(8):m.lib.verify_at(width,m.pos)
                digest=signature_v(v,width)
                assert digest==ref.setdefault(('verify',width),digest)
                times=[]
                for _ in range(5):
                    t=time.perf_counter()
                    for _ in range(15):m.lib.verify_at(width,m.pos)
                    times.append(round((time.perf_counter()-t)*1000/15,4))
                item=dict(width=width,flags=flags,variant=variant,current=index,ms=median(times),trials=times,
                          sha256=digest,mem=memory_stats())
                report.append(item)
                print('timed',index,flags,variant,width,item['ms'],flush=True)
                path.write_text(json.dumps(report,indent=2))
        cache.check(True)
    return report

def realistic(m,session,settings,tag='codec_live',repeat=2,indices=(0,1,2,4,6),limit=384):
    ref={}
    report=[]
    path=here/'experiments/dense'/(tag+'.json')
    for rep in range(repeat):
        for setting in (settings if rep%2==0 else settings[::-1]):
            flags,variant,slots=setting
            change(304)
            rewrite(m,flags)
            m.lib.schedule(variant)
            change(slots)
            session.ask(fixed_input(session,here,2,3840),32,reuse=False)
            for i in indices:
                text=fixed_input(session,here,i,3840)
                session.prefix=None
                m.place(m.prior)
                item=dict(id=i,trial=rep,flags=flags,variant=variant,slots=slots,setting=settings.index(setting))
                for phase in ('cold','warm'):
                    r=session.ask(text,limit,reuse=True)
                    r.pop('text')
                    assert ref.setdefault(i,r['sha256'])==r['sha256']
                    r.update(stats=cache.check(False),mem=memory_stats())
                    print('coded input',rep,*setting,i,phase,r['ttft_ms'],r['decode_tps'],r['stats'][0],flush=True)
                    item[phase]=r
                report.append(item)
                path.write_text(json.dumps(report,indent=2))
            cache.check(True)
    return report

session.auto_slots=None
session.split_index=False
change(304)
run('experiments/profile/swap.py')
swap(m,session,'codec')
run('experiments/dense/transform.py')
with guided(session,HISTORY[3]):
    checked=timed_graphs(m,session,(0,1,3,7,15,12,8,0))
run('experiments/dense/pick.py')
