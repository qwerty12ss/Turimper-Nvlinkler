"""Portable integrity check of both latency experiments against the exported CSVs."""
from pathlib import Path
import csv,statistics as st
D=Path(__file__).resolve().parents[1]/'data'
assert __debug__
def rows(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def med(a,key):return st.median(float(x[key])*1e3 for x in a)
def within(x,y):assert abs(float(x)-y)<.0002,(x,y)
req=rows('requests')
calls=(D/'calls.log').read_text().splitlines()
for pre,mode,cold in (('',5883,'entry'),('p',9979,'pcold')):
    seq=rows(pre+'early')
    results=rows(pre+'warm20')
    proof=rows(pre+'m2proof')
    kl=rows(pre+'m2vocab')
    assert len(seq)==72 and len(results)==len(proof)==3 and len(kl)==18
    for k,n in [(128,2048),(256,1792),(512,1280)]:
        summary,=[r for r in results if int(r['size_k'])==k]
        x,=[r for r in proof if int(r['size_k'])==k]
        comp=[r for r in kl if 'k'+str(k)+'m' in r['variant']]
        assert len(comp)==6 and sum(int(t['positions']) for t in comp)==int(x['vectors'])
        for t in comp:
            assert t['n']==t['m']==t['positions']==t['same_bits']==t['common']
            assert all(float(t[i])==0 for i in ['max','changed_logits','bad_argmax','changed_ids','max_abs'])
        direct=count=0
        for again in ['', 'again']:
            file=f'{pre}tailk{k}m0-vs-{pre}tail{again}k{k}m{mode}'
            block=rows(file)
            for r in block:
                assert r['bytes']==r['direct_bytes'] and int(r['byte_errors'])==int(r['hash_errors'])==0
                direct+=int(r['bytes']);count+=int(r['tensors'])
            for rank in [0,1]:
                types={r['field']:int(r['tensors']) for r in block if int(r['rank'])==rank}
                assert types['target']==1 and types['aux']==5 and types['end_gdn_ssm']==types['start_gdn_ssm']==30
                assert types['end_ple_conv']==1 and types['end_ring']==10
                assert types['end_kv']==types['end_index']>=10
        assert int(x['bytes'])==direct and int(x['tensors'])==count and not int(x['errors'])
        for rank in [0,1]:
            if pre:
                assert calls.count(f'PP20 P {rank} {n} 30 30 0')>=1
                assert calls.count(f'PP20 P {rank} {n} 30 0 0')>=2
            assert calls.count(f'PP20 M2 {rank} 5883 {n} 0')>=2
        q,=[r for r in req if r['tag']==f'{cold}k{k}m{mode}-000-fox-18']
        assert not int(q['cached']) and q['cache_safe']==q['answer_ok']==q['stopped']=='True'
        within(summary['cold_s'],float(q['prefill_s']))
        allk=[r for r in seq if int(r['prompt'])==1024*k]
        assert len(allk)==24 and all(int(r['cached'])==1024*k-n for r in allk)
        assert all((u['id_hash'],u['text_hash'])==(q['id_hash'],q['text_hash']) for u in allk)
        for label,m in [('old',0),('new',mode)]:
            sub=[r for r in allk if int(r['pp20_request'])==m]
            assert len(sub)==12
            for field in ('ttft','server_ttft','prefill','visible','wall'):
                within(summary[label+'_'+field+'_ms'],med(sub,field+'_s'))
        for i in range(0,24,4):
            assert [int(r['pp20_request']) for r in allk[i:i+4]] in [[0,mode,mode,0],[mode,0,0,mode]]
        print('PASS',mode,k,'K',count,'tensors',direct,'bytes',summary['delta_ttft_ms'],'ms TTFT delta')
