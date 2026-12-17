"""Aggregate completed arms, fail on different prompts, responses or inconsistent counters."""
from pathlib import Path
import csv,json,sys,statistics,collections
D=Path(__file__).parent
def read(name):
    return [json.loads(x) for x in (D/'results'/f'{name}.jsonl').read_text().splitlines()]
def write(name,rows):
    with (D/'data'/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def validated(trace,name,scope="project"):
    assert scope in ("project","session","single")
    base=read(trace)
    arm=read(name)
    assert len(base)==len(arm)
    projects,sessions=set(),set()
    for r,b in zip(arm,base):
        for k in ('idx','project','sid','prompt_hash','id_hash','message_hash','action','finish','generated','cached','prompt'):
            assert r[k]==b[k],(name,k,r['tag'])
        h=r.get('h22',{})
        if not h:continue
        key=(r['project'],r['sid'])
        assert h['source']==('session' if scope!='single' and key in sessions else 'project' if scope=='project' and key[0] in projects else 'empty'),(name,key,h['source'])
        assert h['windows']==r['windows']+1 and h['trained_windows']==max(0,h['windows']-2)
        assert not h['skips'] and h['tokens']<=r['generated'] and h['norm_err']<.025
        assert 0<=max(0,h['tokens']-1)-h['rows']<=h['trained_windows'] and h['trained_windows']<=h['rows']<=7*h['trained_windows']
        if h['rows']:
            sessions.add(key);projects.add(key[0])
    return arm
def agg(rows,name,trace):
    def total(k):return sum(r[k]for r in rows)
    def mean(k):return total(k)/len(rows)
    def learn(k):return sum(r['h22'].get(k,0)for r in rows)
    c=collections.Counter(r['h22'].get('source')for r in rows)
    w=total('windows');s=total('decode_s');n=total('generated')
    return dict(arm=name,trace=trace,req=len(rows),generated=n,cached=total('cached'),decode=s,rate=(n-len(rows))/s,
        accepted=int(total('accepted')),drafted=int(total('drafted')),pct=100*total('accepted')/total('drafted'),
        windows=int(w),ms=s*1000/w,ttft=mean('ttft_s'),visible=mean('visible_s'),wall=total('wall_s'),finish_ms=mean('finish_ms'),
        rows=learn('rows'),available=learn('available'),teacher=learn('teacher_hits'),teacher_rows=learn('teacher_rows'),
        empty=c['empty'],project=c['project'],session=c['session'],cpu_ms=learn('cpu_ms'),wait_ms=learn('wait_ms'),wait_slots=learn('wait_slots'),
        published=learn('publishes'),publish_ms=learn('publish_ms'),install_ms=learn('install_ms'),outstanding_ms=sum(r.get('outstanding_ms',0)for r in rows))
def initial():
    data=[]; pairs=[]; arms=['H15','H19','P','C','AB','CAB','PCAB']
    for pos,a in enumerate(arms):
        both=[]
        for t in ['real1','code1']:
            suff=t[0]
            key=['control'+suff+'H15','control'+suff+'WSP_11']+['d'+str(i)+suff+'WSP_11' for i in [1,2,4,6,7]]
            if not (D/'results'/f'{key[pos]}.jsonl').exists() or len(read(key[pos]))!=len(read(t)):continue
            r=validated(t,key[pos]);both+=r
            data.append(agg(r,a,t))
            if pos>=2:
                for x,y in zip(r,read(key[1])):
                    pairs.append(dict(task=t,arm=a,index=x['idx'],action=x['action'],tokens=x['generated'],baseline=int(y['windows']),
                        saved=int(y['windows']-x['windows']),sec=y['decode_s']-x['decode_s'],source=x['h22']['source']))
        if len(both)==len(read('real1'))+len(read('code1')):data.append(agg(both,a,'all'))
    for x in data:
        ctrl={y['arm']:y for y in data if y['trace']==x['trace']}
        x['gain15']=100*(x['rate']/ctrl['H15']['rate']-1)
        x['gain19']=100*(x['rate']/ctrl.get('H19',x)['rate']-1)
        x['saved19']=ctrl.get('H19',x)['windows']-x['windows']
        print(x['arm'],x['trace'],x['windows'],x['saved19'],*[round(x[k],3) for k in ('rate','ms','pct','gain15','gain19','wall','wait_ms')])
    if data:write('agents.csv',data)
    if pairs:write('changes.csv',pairs)
if __name__=='__main__':initial()
