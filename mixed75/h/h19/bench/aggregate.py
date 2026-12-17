from pathlib import Path
import math,statistics,csv,json
D=Path(__file__).parent
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def save(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def stats(a):
    s=lambda k:sum(float(x[k]) for x in a)
    return dict(req=len(a),tokens=s('generated'),decode_s=s('decode_s'),tps=(s('generated')-len(a))/s('decode_s'),accepted=s('accepted'),windows=s('windows'),accept=100*s('accepted')/s('drafted'),ms=s('decode_s')*1000/s('windows'),ttft=s('ttft_s')/len(a),wall=s('wall_s'),cache=s('cached'))
def suite():
    results=D/'results'
    if not (results/'code1.jsonl').is_file():return
    rows=[];splits=[];ref=read(results/'real1.jsonl')+read(results/'code1.jsonl')
    base=stats(ref)
    def add(arm,q):
        assert len(q)==len(ref)
        for k in ['id_hash','message_hash','prompt_hash','cached','generated']:
            assert all(x[k]==v[k]for x,v in zip(q,ref)),(arm,k)
        s=stats(q)
        s.update(arm=arm,pct=100*(s['tps']/base['tps']-1),saved=base['windows']-s['windows'])
        rows.append(s)
        print(arm,' '.join(f'{k}={s[k]:.3f}'for k in ['tps','pct','accept','windows','ms','wall']))
        for g in sorted(set(x['project'] for x in q)):
            u=stats([x for x in q if x['project']==g]); v=stats([x for x in ref if x['project']==g])
            splits.append(dict(arm=arm,group=g,pct=100*(u['tps']/v['tps']-1),saved=v['windows']-u['windows'],**u))
    add('H15',ref)
    for p in sorted(results.glob('r*.jsonl')):
        if p.name=='real1.jsonl':continue
        c=p.with_name('c'+p.name[1:])
        if not c.is_file():continue
        q=read(p)+read(c)
        if len(q)==len(ref):add(p.stem[1:],q)
    for p in sorted(results.glob('fr*.jsonl')):
        c=p.with_name('fc'+p.name[2:])
        if not c.is_file():continue
        q=read(p)+read(c)
        if len(q)==len(ref):add('F'+p.stem[2:],q)
    save(D/'data/agents.csv',rows)
    save(D/'data/projects.csv',splits)
if __name__=='__main__':suite()
