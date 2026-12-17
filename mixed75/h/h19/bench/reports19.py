from aggregate import *
D=Path(__file__).parent
def table(file):return list(csv.DictReader((D/'data'/file).open()))
def agent():
    by={r['arm']:r for r in table('agents.csv')}
    def rate(a,k):return float(by[a][k])
    x=rate('FH15','tps')
    p=[]
    for arm in [k for k in by if k.startswith('F')]:
        u=by[arm]
        p.append(dict(arm=arm,main_pct=100*(rate(arm,'tps')/x-1),h17_pct=100*(rate(arm,'tps')/rate('FH17','tps')-1),window_pct=100*(rate(arm,'tps')/rate('FWH15','tps')-1),wall_saved=rate('FH15','wall')-rate(arm,'wall'),tps=u['tps'],windows=u['windows'],accepted=u['accepted'],accept=u['accept'],period=u['ms'],wall=u['wall']))
    save(D/'data/paired-agents.csv',p)
    a=read(D/'results/frH15.jsonl')+read(D/'results/fcH15.jsonl')
    b=read(D/'results/frWSP_11.jsonl')+read(D/'results/fcWSP_11.jsonl')
    q=[]
    for group in sorted({(x['project'],x['sid'])for x in a}):
        rows=[[x for x in z if (x['project'],x['sid'])==group]for z in [a,b]]
        c,d=map(stats,rows)
        q.append(dict(project=group[0],session=group[1],requests=len(rows[0]),tokens=c['tokens'],saved=c['windows']-d['windows'],old=c['tps'],new=d['tps'],pct=100*(d['tps']/c['tps']-1),wall_saved=c['wall']-d['wall']))
    save(D/'data/paired-sessions.csv',q)
    print('paired sessions',min(x['pct']for x in q),max(x['pct']for x in q),sum(x['wall_saved']>0 for x in q))
    for v in ['FH15','FH17','FWSP_11','FWSP_63']:
        print(v,*(round(float(x[k]),3) for x in p if x['arm']==v for k in ['main_pct','h17_pct','window_pct','wall_saved']))
    for t in (a,b):
        print('warm ttft',statistics.mean(x['ttft_s'] for x in t if x['cached']),'visible',statistics.mean(x['visible_s']for x in t),'APC',sum(x['prefix_hits'] for x in t),sum(x['prefix_queries']for x in t))
    allrows=[]
    for path in sorted((D/'results').glob('*.jsonl')):
        if path.name.startswith(('event','prof','au','ac')):continue
        obs=read(path)
        v=read(D/'results/real1.jsonl') if len(obs)==35 else read(D/'results/code1.jsonl')
        assert len(obs)==len(v)
        for x,r in zip(obs,v):
            for k in ['prompt_hash','id_hash','message_hash','cached','generated','action','idx','finish']:
                assert x[k]==r[k],(k,x['tag'])
            assert not x['preemptions']
        allrows.extend(obs)
    save(D/'data/runs.csv',allrows)
    print('validated clean requests',len(allrows))
if __name__=='__main__':agent()
