from pathlib import Path
import csv,statistics as st
d=Path('data')
def read(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def save(name,rows):
    with (d/name).open('w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0].keys());c.writeheader();c.writerows(rows)
checks=[];times=[]
for k in (128,256,512):
    files=sorted(d.glob(f'freshrefk{k}m18171-vs-*m24001.csv'))
    assert len(files)==2
    agg=[r for p in files for r in read(p)]
    for p in files:
        for rank in [0,1]:
            for phase in ('000','001'):
                fields={r['field'] for r in read(p) if int(r['rank'])==rank and f'-{phase}-' in r['ref']}
                assert {'raw_embed','positions','input_ids','hidden_states','target','aux','end_gdn_ssm','end_gdn_conv','end_ple_conv'}<=fields,fields
    sums={s:sum(int(r[s]) for r in agg) for s in ('tensors','bytes','direct_bytes','byte_errors','hash_errors')}
    assert sums['bytes']==sums['direct_bytes'] and sums['byte_errors']==sums['hash_errors']==0
    v=[r for r in read(d/'vocab24.csv') if f'k{k}m18171' in r['ref'] and 'm24001' in r['variant']]
    assert len(v)==4 and all(r['n']==r['m']==r['positions']==r['same_bits']==r['common'] and not float(r['max']) for r in v)
    checks.append(dict(k=k,**sums,vectors=sum(int(r['n']) for r in v),width=248320,max_kl=max(float(r['max']) for r in v)))
    if not (d/'requests.csv').is_file():continue
    for cache in [False,True]:
        for mode in [18171,24001]:
            rows=[r for r in read(d/'requests.csv') if r['tag'].startswith('warmk' if cache else 'heldv') and int(r['prompt'])==1024*k and bool(int(r['cached']))==cache and int(r['pp20_request'])==mode]
            assert len(rows)==(16 if cache else 2)
            fields='cached prefill_s prefill_uncached_tps ttft_s server_ttft_s visible_s wall_s decode_tps window_ms accepted_pct prefix_hits prefix_queries mm_hits mm_queries'.split()
            times.append(dict(k=k,cache=cache,mode=mode,n=len(rows),**{s:st.mean([float(r[s]) for r in rows]) for s in fields}))
save('exact24.csv',checks)
if times:save('times24.csv',times)
