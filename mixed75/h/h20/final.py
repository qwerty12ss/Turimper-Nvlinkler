"""Pair H20 with same-process H19 and the archived H15 speed control."""
from pathlib import Path
import math,csv
D=Path(__file__).parent/'data'
def load(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def aggregate(seq):
    s=lambda k:sum(float(r[k]) for r in seq)
    return dict(cases=len(seq),tokens=s('generated'),cached=s('cached'),decode=s('decode_s'),
            tps=(s('generated')-len(seq))/s('decode_s'),window=s('decode_s')*1000/s('windows'),
            windows=s('windows'),accept=s('accepted')*100/s('proposed'),ttft=s('ttft_s')/len(seq),
            visible=s('visible_stream')/len(seq),prefill=s('prefill_s'),wall=s('wall_s'))
def calculate():
    series=load('six')
    audit=load('six-kl')
    assert len(series)==30 and len(audit)==6
    cache={256:260352,512:523008}
    by_arm={arm:[x for x in series if x['engine']==arm and x['phase']=='warm'] for arm in ['H19','H20']}
    by_arm['H15 archive']=load('reference')
    assert all(len(q)==6 for q in by_arm.values())
    assert all(r['positions']==r['common']==r['n']==r['m']==r['same_bits'] and not int(r['bad_argmax']) and not float(r['max']) for r in audit)
    assert sum(int(x['positions']) for x in audit)==47229
    for x in series+by_arm['H15 archive']:
        assert int(x['image'])==1024 and x['finish']=='stop'
        assert int(x['cached'])==(0 if x['phase']=='cold' else cache[int(x['k'])])
    warm={a:aggregate(s) for a,s in by_arm.items()}
    for phase in ('warm','audit','cold'):
        q=[r for r in series if r['engine']=='H20' and r['phase']==phase]
        assert [x['windows'] for x in q]==[x['windows']for x in by_arm['H20']]
    pairs=[]
    for a,b,c in zip(by_arm['H15 archive'],by_arm['H19'],by_arm['H20']):
        assert all(a[k]==b[k]==c[k] for k in ['task','k','prompt','image','generated','cached','reasoning_tokens'])
        r,t,u=(aggregate([x])for x in (a,b,c))
        pairs.append(dict(task=a['task'],k=a['k'],h15=r['tps'],h19=t['tps'],h20=u['tps'],
            gain19=100*(u['tps']/t['tps']-1),gain15=100*(u['tps']/r['tps']-1),saved=t['windows']-u['windows'],wall_saved=t['wall']-u['wall']))
    rows=[dict(arm=k,**warm[k]) for k in ('H15 archive','H19','H20')]
    rows.append(dict(arm='H20 cold',**aggregate([x for x in series if x['phase']=='cold'])))
    save('summary',rows);save('changes',pairs)
    print(*(str(r) for r in rows),sep='\n')
    print(*(str(r) for r in pairs),sep='\n')
if __name__=='__main__':calculate()
