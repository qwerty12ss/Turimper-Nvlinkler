"""Offline cross-checks for archived metrics. No tokens, CUDA, live server, or external modules."""
import collections,csv,json,math,statistics,sys
from pathlib import Path
root=Path(__file__).resolve().parent/'data'
def get(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def exact(name,n,pos):
    q=get(name)
    assert len(q)==len(set(a['variant']for a in q))==n
    assert sum(int(a['positions']) for a in q)==pos
    for a in q:
        assert len({int(a[k]) for k in ('n','m','common','positions','same_bits')})==1
        assert all(float(a[k])==0 for k in ('bad_argmax','changed_ids','changed_logits','max_abs','mean','p95','max'))
    return pos
def check_agents(seq):
    assert len({(a['req'],a['cached'],a['generated'])for a in seq})==1
    for a in seq:
        assert math.isclose((int(a['generated'])-int(a['req']))/float(a['decode']),float(a['rate']))
        assert math.isclose(float(a['decode'])*1000/int(a['windows']),float(a['ms']))
        assert math.isclose(100*int(a['accepted'])/int(a['drafted']),float(a['pct']))
        assert int(a['drafted'])==7*int(a['windows'])
def initial():
    n=0
    for prefix in ('','b-','c-'):
        q=get(prefix+'short')
        assert len(q)==45
        for k,m in [('128',129024),('256',260352),('512',523008)]:
            v=[a for a in q if a['k']==k]
            assert len(v)==15 and len({(s['id_hash'],s['text_hash'])for s in v})==1
            assert [(int(s['cached']),s['hit']) for s in v]==[(0,'False')]+[(m,'True')]*14
            assert all(s['answer_ok']==s['stopped']=='True' and int(s['image_tokens'])==1024 for s in v)
        n+=exact(prefix+'short-kl',18,1116)
        for trace in ['real1','code1','all']:
            check_agents([x for x in get(prefix+'agents') if x['trace']==trace])
    for arm in ('FullAudit','CAudit'):
        n+=exact(arm+'r-agent-kl',35,14461)
        n+=exact(arm+'c-agent-kl',12,3953)
    print('short / agents exact comparisons by position',n)
    for bits in ('1','511'):
        q=collections.defaultdict(list)
        for r in get('shared'):
            if r['bits']==bits:q[int(r['local']),int(r['trial'])].append(float(r['us']))
        assert len(q)==82 and all(len(s)==2 for s in q.values())
        u,v=[[max(q[i,j]) for j in range(41)]for i in range(2)]
        print('shared',bits,statistics.median(u),statistics.median(v),sum(x>y for x,y in zip(u,v)))
def six():
    n=exact('six-kl',12,94458)
    q=get('six')
    assert len(q)==48
    summary=get('six-summary')
    for s in summary:
        z=[x for x in q if (x['engine'],x['phase'])==(s['arm'],s['phase']) and s['k'] in (x['k'],'all')]
        assert len(z)==int(s['requests'])==(6 if s['k']=='all' else 3)
        def total(k):return sum(float(a[k])for a in z)
        assert math.isclose(float(s['decode_tps']),(total('generated')-len(z))/total('decode_s'))
        assert math.isclose(float(s['win_ms']),1e3*total('decode_s')/total('windows'))
        assert math.isclose(float(s['pct']),100*total('accepted')/total('proposed'))
        for k in ('windows','cached','accepted'):assert total(k)==float(s[k])
    assert len(summary)==15
    for x in get('quality'):
        z=[t for t in q if (t['k'],t['task'])==(x['k'],x['task'])]
        assert len(z)==int(x['runs'])==8
        assert all(int(s['image'])==1024 and s['finish']=='stop' and s['generated']==x['tokens'] for s in z)
        assert all(int(s['cached'])==(0 if s['phase']=='cold' else {'256':260352,'512':523008}[x['k']])for s in z)
    assert len(get('quality'))==6
    assert len(get('activity'))==12
    for a in get('activity'):
        v=[s for s in q if (s['task'],s['k'],s['engine'])==(a['task'],a['k'],a['arm'])]
        assert len({float(x['windows']) for x in v})==1 and float(v[0]['windows'])==int(a['windows'])
        assert not int(a['skips'])
    assert len(get('pairs-total'))==6 and len(get('pairs'))==36
    for p in get('pairs-total'):
        z=[t for t in get('pairs')if (t['engine'],t['control'])==(p['engine'],p['control'])]
        assert len(z)==6
        benefit=sum(float(t['base_s'])-float(t['decode_s']) for t in z)
        assert math.isclose(benefit*1000,float(p['saved_by_count_ms'])+float(p['saved_by_cost_ms']),abs_tol=1e-6)
    print('historical full-vocabulary comparisons by position',n)
def tail():
    q=get('field-endpoints')
    assert len(q)==12
    f=[t for t in get('field')if t['trace']=='all']
    assert len(f)==5
    check_agents(f)
    print('field',sum(r['ok']=='True'for r in q),'of',len(q),'requests',f[0]['req'])
    a=[t for t in get('scopes') if t['trace']=='all']
    check_agents(a)
    assert len(a)==8
    for r in a:
        assert int(r['req'])==47
        if r['scope']=='H19':continue
        assert tuple(int(r[k])for k in ('empty','project','session'))=={'single':(47,0,0),'session':(8,0,39),'project':(4,4,39)}[r['scope']]
    print('transfer controls',len(a))
def diagnostic():
    d={int(x['stride']):x for x in get('density')}
    v={x['method']:x for x in get('selection')}
    assert set(d)=={16,4,1} and set(v)=={'cycle','highest','importance17','importance41'}
    for x in [*d.values(),*v.values()]:
        assert int(x['windows'])==3075 and int(x['eligible'])==12529 and int(x['rows'])==13481 and int(x['baseline'])==10892
        assert int(x['hits'])-int(x['baseline'])==int(x['net'])==int(x['won'])-int(x['lost'])
        assert math.isclose(float(x['delta_ce'])/12529,float(x['ce_mean']))
    parts=get('selection-parts')
    assert len(parts)==140
    assert {int(x['sampled'])for x in v.values()}=={207}
    for key in ('net','hits','first2','delta_ce'):assert d[16][key]==v['cycle'][key]
    for key,row in v.items():
        subset=[x for x in parts if x['method']==key]
        assert [int(x['idx'])for x in subset]==list(range(35))
        for c in ('windows','eligible','baseline','hits','won','lost','first2'):
            assert int(row[c])==sum(int(x[c])for x in subset)
    print('density and gradient selection validated',len(parts))
if __name__=='__main__':
    initial()
    if '--initial' not in sys.argv:six()
    if len(sys.argv)==1:
        tail()
        diagnostic()
