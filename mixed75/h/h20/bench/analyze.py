"""Aggregate by aligned calls. Ratios of sums, not means of short rates."""
import csv,json,sys
from pathlib import Path
D=Path(__file__).parent
def read(name,ext='.jsonl'):
    return list(map(json.loads,(D/'results'/(name+ext)).read_text().splitlines()))
def save(name,rows):
    if not rows:return
    with (D/'data'/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def aggregate(seq):
    s=lambda k:sum(r[k] for r in seq)
    return dict(req=len(seq),generated=s('generated'),cached=s('cached'),decode=s('decode_s'),rate=(s('generated')-len(seq))/s('decode_s'),
                accepted=s('accepted'),drafted=s('drafted'),pct=100*s('accepted')/s('drafted'),windows=s('windows'),ms=s('decode_s')*1000/s('windows'),
                ttft=s('ttft_s')/len(seq),visible=s('visible_s')/len(seq),wall=s('wall_s'),finish_ms=s('finish_ms')/len(seq))
def same(ref,q):
    assert len(ref)==len(q)
    for k in ('idx','project','sid','prompt_hash','id_hash','message_hash','cached','generated','action'):
        assert all(x[k]==v[k] for x,v in zip(q,ref)),k
def compare():
    controls={'H15':read('real1')+read('code1')}
    ref=controls['H15']
    first_count=len(read('real1'))
    assert len(ref)>35
    for name in ['WSP_11']+['WSP_%d_11'%n for n in (2,4,8,16,32)]:
        q=read('pr'+name)+read('pc'+name)
        same(ref,q)
        controls[name]=q
    h19=controls['WSP_11']
    base=aggregate(h19)
    stats=[]; sessions=[]; steps=[]
    for arm,q in controls.items():
        a=aggregate(q)
        stats.append(dict(arm=arm,**a,gain=100*(a['rate']/base['rate']-1),saving=base['windows']-a['windows']))
        last={}
        for i,(r,h) in enumerate(zip(q,h19)):
            key=r['project'],r['sid']
            if i==first_count:last={}
            if 'experts' in r:
                assert r['source']==('session' if key in last else 'project' if any(k[0]==key[0] for k in last) else 'empty'),(arm,key,i)
                prev=last.get(key,dict(switches=0,replacements=0,seen=0))
                row={k:r[k] for k in ('project','sid','action','idx','source','experts','leader','winners','generated','windows','decode_s','accepted_pct','wall_s')}
                row.update(saved=h['windows']-r['windows'],**{k:r[k]-prev[k] for k in ('switches','replacements','seen')})
                assert 0<=row['switches']<=row['seen']<=row['windows']
                steps.append(row)
            last[key]=r
        for key in sorted({(x['project'],x['sid']) for x in q}):
            filt=lambda seq:[r for r in seq if (r['project'],r['sid'])==key]
            a,b=aggregate(filt(q)),aggregate(filt(h19))
            sessions.append(dict(arm=arm,project=key[0],sid=key[1],gain=100*(a['rate']/b['rate']-1),saved=b['windows']-a['windows'],**a))
    for k,x in [('agents',stats),('sessions',sessions),('switches',steps)]:save(k+'.csv',x)
    for r in stats:print(r['arm'],*(round(r[k],4) for k in ['rate','windows','pct','ms','wall','gain']))
    for n in (2,4,8,16,32):
        q=[r for r in steps if r['experts']==n]
        print(n,*(sum(r[k] for r in q) for k in ('switches','replacements','seen')))
    win=min(stats[2:],key=lambda r:(r['decode'],r['wall']))
    print('Best clean decode among expert configurations',win['arm'])
    return win['arm']
def audit(arm):
    rows=[]
    for prefix in ('ar','ac'):
        ref=read(prefix+'H15')
        q=read(prefix+arm)
        same(ref,q)
        original=read('p'+prefix[1:]+arm)
        same(original,q)
        checks=read(prefix+arm,'.kl')
        assert len(checks)==len(ref)
        for chk,clean,run in zip(checks,original,q):
            assert chk['same_bits']==chk['positions']==chk['n']==chk['m']==chk['common']==clean['generated']
            assert not (chk['bad_argmax'] or chk['max'] or chk['changed_logits'])
            for k in ['leader','seen','switches','replacements','winners','windows']:
                assert clean[k]==run[k],(k,clean['tag'])
            rows.append(chk)
    save('agent-kl.csv',rows)
    print('exact',len(rows),sum(r['positions'] for r in rows))
if __name__=='__main__':
    a=compare()
    if 'select' in sys.argv:
        with (D/'selection').open('x') as f:print(a,file=f)
    if 'audit' in sys.argv:audit((D/'selection').read_text().strip())
