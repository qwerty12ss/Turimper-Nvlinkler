"""Export whitelisted scores, counters and digests only. Never copy text, IDs or signatures."""
import collections,csv,hashlib,json,sys
from pathlib import Path
from statistics import median
root,out=map(Path,sys.argv[1:3])
root=root.resolve()
partial='--partial' in sys.argv
traces=Path((root/'trace-path').read_text().strip())
def save(filename,table):
    if partial:return
    with (out/filename).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
def get(f):
    return json.loads(f.read_text())
def rep(ids):
    # Longest adjacent repeated sequence of 1..256 tokens with >=3 full copies.
    size=0
    for p in range(1,257):
        count=0
        for a,b in zip(ids,ids[p:]):
            count=count+1 if a==b else 0
            if count>=p*2:size=max(size,(1+count//p)*p)
    return size
def split(seq,k,t,reason,limit):
    offset=1
    counts=collections.defaultdict(list)
    for n in seq:
        assert 1<=n<=8
        if offset+n>limit:section='end'
        elif offset<reason<offset+n:section='cross'
        elif offset<reason:section='reasoning'
        else:section='content'
        counts[section].append(n-1)
        offset+=n
    for name,lens in counts.items():
        d=dict(k=k,task=t,section=name,windows=len(lens),accepted=sum(lens),accept_pct=sum(lens)*100/(7*len(lens)))
        d.update({'accepted_'+str(i):lens.count(i) for i in range(8)})
        yield d
req=[];tests=[];kl=[];diff=[];bins=[]
for k in (256,512):
    for task in ('guide','print','scene'):
        if partial and not (root/f'done-{k}-{task}').exists():continue
        record={}
        refpath=root.parent/'H14-accept/results'/f'H14-{k}-{task}-warm'
        ids=get(refpath/'ids.json')
        text=(refpath/(task+'.txt')).read_bytes()
        for engine,phase in [('H15','cold'),('H14','warm'),('H15','warm'),('H14','audit'),('H15','audit')]:
            tag=f'{engine}-{k}-{task}-{phase}'
            folder=root/'results'/tag
            r=get(folder/'row.json')
            meta=get(folder/(task+'.json'))
            assert ids==get(folder/'ids.json') and (folder/(task+'.txt')).read_bytes()==text
            assert meta['matched_ids'] and meta['request_limit'] is None and meta['effort']=='high'
            assert len(ids)==r['generated'] and r['finish']=='stop'
            if phase=='audit':
                seq=(traces/tag/'0.lengths').read_bytes()
                if engine=='H14':
                    reference=seq
                    assert len(seq)>=r['windows']
                    active=seq[:int(r['windows'])]
                    assert sum(active)-len(active)==r['accepted']
                    bins.extend(split(active,k,task,r['reasoning_tokens'],r['generated']))
                else:assert seq==reference
                continue
            fields=('k task engine phase graph prompt image generated reasoning_tokens cached enabled '
                    'hit quick encoder_ms repair ttft_s visible_stream prefill_s prefill_tps decode_s '
                    'decode_tps window_ms accepted proposed accepted_pct windows wall_s finish').split()
            req.append({**{col:r[col] for col in fields}, 'remaining':r['prompt']-r['cached'],
                        'qsa_ranks':len(r['tail']),'mm_hit':meta['metrics'].get('mm_cache_hits_total',''),
                        'mm_query':meta['metrics'].get('mm_cache_queries_total','')})
            if phase=='warm':record[engine]=r
        a,b=record['H14'],record['H15']
        for field in ('generated','accepted','proposed','windows','cached','hit','reasoning_tokens'):
            assert a[field]==b[field]
        d=dict(k=k,task=task,first='H14' if (len(diff)%2==0) else 'H15')
        for field in ('ttft_s','visible_stream','wall_s','prefill_s','decode_s'):
            d[field+'_saved_ms']=round((a[field]-b[field])*1000,4)
        diff.append(d)
        print(k,task,[round(v,1) for v in list(d.values())[3:]])
        kl.append(get(root/f'kl-{k}-{task}.json'))
        tests.append(dict(k=k,task=task,identical_runs=5,generated=len(ids),
                     repeated_span=rep(ids),committed_windows=int(a['windows']),captured_windows=len(seq),
                     sequence_sha256=hashlib.sha256(seq).hexdigest(),
                     ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                     answer_sha256=hashlib.sha256(text).hexdigest(),
                     request_sha256=meta['request_sha256'],image_sha256=meta['image_sha256'],input_sha256=meta['input_sha256']))
save('requests.csv',req)
save('repetition.csv',tests)
save('full_kl.csv',kl)
save('deltas.csv',diff)
save('accepted.csv',bins)
for label in ['reasoning','content']:
    rows=[r for r in bins if r['section']==label]
    print(label,sum(r['windows'] for r in rows),round(sum(r['accepted'] for r in rows)*100/(7*sum(r['windows'] for r in rows)),3))
if not partial:
    assert len(kl)==6
    save('quality.csv',list(csv.DictReader((root/'quality.csv').open())))
