"""Portable reconciliation of H13 data. No model or private inputs required."""
import csv,statistics as st,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((root/'tables'/(name+'.csv')).open()))
def check():
    if (root/'SHA256SUMS').exists():
        for r in (root/'SHA256SUMS').read_text().splitlines():
            h,n=r.split('  ',1)
            assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    delta=[]
    req=read('requests')
    pairs=[s for s in read('paired') if s['series'].startswith('time') and s['phase']=='time']
    assert len(pairs)==60 and all(r['ids']==r['txt']=='True' for r in pairs)
    for k in ['128','256','512']:
        sets=[]
        for m in ['0','4']:
            xs=[r for r in req if r['tag'].startswith('final'+k+'-') and r['mode']==m and r['phase']=='clean']
            assert len(xs)==3
            summary=next(y for y in read('final') if y['phase']=='clean' and y['k']==k and y['mode']==m)
            assert summary['matches']=='3'
            for key,field,func in [('ttft','ttft',st.median),('dec','mean_dec',st.mean),('pp','mean_pp',st.mean),('win','win',st.median)]:
                assert abs(float(summary[field])-func(float(r[key]) for r in xs))<.001
            pct=100*sum(float(r['accepted']) for r in xs)/sum(float(r['drafted']) for r in xs)
            assert abs(float(summary['weighted_accept'])-pct)<.001
            sets.append({r['case']:r for r in xs})
        for task in ('fox','fields','text'):
            a,b=(s[task] for s in sets)
            assert all(a[t]==b[t] for t in ['id_hash','text_hash','generated','windows','drafted','accepted','cached','uncached'])
            delta.append(float(a['ttft'])-float(b['ttft']))
    print('TTFT savings (ms)',min(delta),st.median(delta),max(delta))
    eq=read('accuracy')
    assert len(eq)==18 and sum(int(x['positions']) for x in eq)==1200
    assert all(r['same_bits']==r['common']==r['positions']==r['n']==r['m'] and not float(r['max']) and not int(r['bad_argmax']) for r in eq)
    for stem in ('fixedAB','fixedBA'):
        rows=json.loads((root/'apc'/stem/'verified.json').read_text())
        checks=[r['comparison'] for r in rows if 'comparison' in r]
        assert len(rows)==10 and len(checks)==6
        for c in checks:
            assert c['same_logits'] and c['width']==248320 and c['first_diff_zero_based'] is None
            assert c['left_n']==c['right_n']==79 and not c['first_kl_lr']
    assert all(r['same']=='True' for r in read('eviction'))
    rows=read('chain')
    for m in ['0','2','3','4']:
        a=[s for s in rows if s['mode']==m and s['role'] in ['tool','next']]
        assert len(a)==8 and all(s['same']==s['valid']=='True' for s in a)
        for t in '0123':
            assert {s['role'] for s in a if s['trial']==t}=={'tool','next'}
        totals=[sum(float(x['wall']) for x in a if x['trial']==t) for t in '0123']
        print('Two wall times, ms',m,round(st.median(totals),2),[round(x,2) for x in totals])
    c={x['role']:x for x in read('cancel')}
    assert c['abort_prefill']['partial']=='True' and int(c['abort_prefill']['steps'])==0
    d=c['abort_decode']
    assert d['early_close']=='True' and int(d['steps'])<int(d['expected_steps']) and d['idle']=='True'
    for name,reuse in [('check_prefill',0),('check_decode',2),('check_resume',2)]:
        r=c[name]
        assert int(r['reuse'])==reuse and r['same']==r['valid']=='True' and r['verifies']=='4'
    print('OK')
if __name__=='__main__':check()
