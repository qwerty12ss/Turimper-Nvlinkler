"""Deployment-independent calibration. Inputs used for testing are disjoint."""
TRAIN=[
    "Выведи квадраты чисел от 1 до 32 через запятую.",
    "Write a Python program for merging two sorted iterators, include a doctest.",
    "Переведи на английский. Летом на нашей станции идут дожди, а осенью выпадает снег. Объясни выбор времён глаголов.",
    "Напиши небольшой рассказ о корабле, который зимой остался во льдах.",
    "Compare two common cache replacement policies. Give a short example in C.",
    "Сколько способов выбрать двоих из 14 человек если соседей выбирать нельзя? Все стоят в ряд.",
    "Составь короткий план посадки яблонь на даче в средней полосе. Обоснуй порядок.",
    "Implement an HTML page with a button that changes the background color, without external libraries.",
    "Выпиши все простые числа меньше 250, по одному числу в строке.",
    "Объясни простыми словами как из скалярного произведения получается косинус угла. Приведи пример вычислений.",
]
def routes(m,session,items,limit=192):
    data=[]
    for q in items:
        ids=session.encode(q,'low')
        m.reset()
        m.clear_hist()
        bp.prefill(m,ids[:-1])
        first=m.step(ids[-1])
        pref=torch.stack([r.cpu() for r in m.hist.values()])
        m.clear_hist()
        out=[first]
        t=time.perf_counter()
        while len(out)<limit and out[-1]!=session.eos:
            out.append(m.step(out[-1]))
        dur=time.perf_counter()-t
        d=torch.stack([r.cpu() for r in m.hist.values()])
        print(len(out),round((len(out)-1)/dur,1),round(m.hit_rate(),4),flush=True)
        data.append((ids,out,pref,d))
    return data

def evaluate_prior(cal,samples,slots=309):
    base=torch.tensor(list(profile.values()))
    train=sum(x[3] for x in cal)
    out={}
    for s in [slots,352,368]:
        for name,prior in [('base',base),('cal',train),('mix',train+base)]:
            for alpha in (0,1,4,16):
                hits=[]
                for _,_,p,d in samples:
                    value=prior.float()+alpha*p
                    resident=value.argsort(dim=1,descending=True,stable=True)[:,:s]
                    hits.append(float(d.gather(1,resident).sum()/d.sum()))
                out[f'{s}_{name}_{alpha}']=[round(r,5) for r in hits]
    (here/'experiments/draft/routes.json').write_text(json.dumps(out,indent=2))
    print(sorted(out.items(),key=lambda x:-sum(x[1]))[:3])
    return {str(k):row.tolist() for k,row in zip(m.hist,train+base)}
cal=routes(m,bsession,TRAIN)
samples=routes(m,bsession,sample_prompts)
mixprior=evaluate_prior(cal,samples)
