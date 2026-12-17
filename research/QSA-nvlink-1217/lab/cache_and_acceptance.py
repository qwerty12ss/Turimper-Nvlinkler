"""Reconcile engine cache and per-position DFlash2 counters with all A requests."""
from aggregate import A,load,save
from pathlib import Path
import csv,sys,json,ast

def extract():
    def write(name,data):
        with (A/'data'/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');w.writeheader();w.writerows(data)
    short=[];positions=[]
    for k in (64,128,256,512):
        for phase in ['cold','prime','speed','control']:
            for line in (A/'results'/f'{phase}a{k}'/'results.jsonl').read_text().splitlines():
                r=json.loads(line)
                if phase=='prime' and r['cached']:continue
                assert r['cache_safe'] and not r['mismatch'] and r['verified138'] and r['prompt_ids_equal']
                cols='tag graph image_start image_tokens prefix_hits prefix_queries engine_cached mm_queries mm_hits'.split()
                short.append(dict(k=k,**{c:r[c] for c in cols}))
    for r in load(A/'data/six.csv'):
        p=A/'private/long'/('-'.join([r[c] for c in ['graph','k','task','phase']]))/(r['task']+'.json')
        raw=json.loads(p.read_text())
        m=raw['metrics']
        assert m['num_preemptions_total']==0
        assert m['spec_decode_num_drafts_total']==float(r['windows'])
        assert m['spec_decode_num_draft_tokens_total']==float(r['proposed'])
        assert m['spec_decode_num_accepted_tokens_total']==float(r['accepted'])
        assert int(r['image'])==raw['usage']['prompt_tokens_details']['multimodal_tokens']['image']
        positions.append(dict(**{c:r[c] for c in ['k','task','phase','graph']},prefix_hits=int(m['prefix_cache_hits_total']),
                              **{f'accepted_at_{i+1}':int(m['spec_decode_num_accepted_tokens_per_pos_total:'+str(i)]) for i in range(7)}))
    write('cache-events.csv',short)
    write('draft-events.csv',positions)
def main():
    if '--extract' in sys.argv:extract()
    short=load(A/'data/cache-events.csv')
    positions=load(A/'data/draft-events.csv')
    assert len(positions)==66 and len(short)==392
    summary=[]
    for k in (64,128,256,512):
        runs={x['tag']:x for x in load(A/'data'/f'shorta{k}.csv')}
        batch=[r for r in short if int(r['k'])==k]
        assert len(batch)==98 and len(set(r['tag'] for r in batch))==98
        base=k*1024;apc=base//2304*2304
        for r in batch:
            x=runs[r['tag']]
            assert x['graph']==r['graph'] and int(x['image_tokens'])==int(r['image_tokens'])==1024
            assert float(r['prefix_queries'])==base and float(r['engine_cached'])==float(r['prefix_hits'])==int(x['cached'])
            assert int(x['cached'])==(apc if x['tag'].startswith(('speed','control')) else 0)
            assert float(r['mm_hits'])==float(r['mm_queries'])==0
        [offset]=set(int(r['image_start']) for r in batch)
        assert offset+1024<=apc
        [covered]=set(int(ast.literal_eval(runs[r['tag']]['encoder14'])[0][1]) for r in batch if float(r['prefix_hits'])>0)
        assert sum(float(r['prefix_hits'])>0 for r in batch)==96
        summary.append(dict(k=k,cold=2,timed_warm=96,prompt=base,apc=apc,apc_pct=apc/base*100,uncached=base-apc,
                        image_start=offset,image_end_exclusive=offset+1024,segment_tokens=covered,mm_queries=0,mm_hits=0))
    save('cache_detail',summary)
    cases=load(A/'data/six.csv')
    proof=[]
    for k in ('256','512'):
        for t in ('guide','print','scene'):
            subset=[r for r in cases if r['k']==k and r['task']==t]
            assert len(subset)==11
            counts=set()
            for r in subset:
                [q]=[x for x in positions if all(x[c]==r[c] for c in ['k','task','phase','graph'])]
                assert int(q['prefix_hits'])==int(r['cached'])==(0 if r['phase']=='cold' else int(k)*1024//2304*2304)
                y=tuple(int(q['accepted_at_'+str(j)]) for j in range(1,8))
                assert y==tuple(sorted(y,reverse=True)) and sum(y)==float(r['accepted'])
                counts.add(y)
            [v]=counts
            n=int(float(r['windows']))
            assert 7*n==float(r['proposed'])
            proof.append((k,t,n,v))
    hist=[]
    for k,t,n,v in proof+[('all','all',sum(b[2] for b in proof),tuple(map(sum,zip(*(b[3] for b in proof)))))]:
        for i,num in enumerate(v):
            hist.append(dict(k=k,task=t,position=i+1,windows=n,accepted=num,of_windows_pct=num*100/n,of_previous_pct=num*100/(v[i-1] if i>0 else n)))
    save('draft_by_position',hist)
    print('Cache checks OK, 392 short + 66 full. All tasks identical per-position counts for 11 requests')
    print([(h['position'],h['accepted'],round(h['of_windows_pct'],2)) for h in hist[-7:]])
if __name__=='__main__':main()
