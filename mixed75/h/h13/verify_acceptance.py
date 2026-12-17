"""Verify the stored selected mode. No local weights or prompts needed."""
from pathlib import Path
import csv,statistics as st,hashlib,json
import verify_tables

base=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((base/'acceptance'/(n+'.csv')).open()))
def check():
    verify_tables.check()
    v=json.loads((base/'selected.json').read_text())
    assert v['mode13']==dict(mode=2,fast_plan=True,trace=False,verify=False)
    assert v['apc13-mode']==2 and v['policy12']==138 and not v['deployed']
    r=read('requests')
    assert len(r)==57
    assert all(x['mismatch']=='0' and float(x['preemptions'])==0 and x['arm_L']==x['verified138']=='True' for x in r)
    matched=read('matched')
    assert len(matched)==18
    nums=[]
    wall=[]
    assert sum(int(x["generated"]) for x in matched)==4322
    days=read('performance')
    for k in ('128','256','512'):
        rows=[x for x in r if x['k']==k]
        assert len(rows)==19
        proof=[x for x in rows if x['phase']=='verify']
        assert len(proof)==1 and proof[0]['verifies']=='4' and proof[0]['reuse']=='2'
        assert proof[0]['fast_plan']=='True' and proof[0]['keep']=='False'
        for mode in ('0','2'):
            clean=[x for x in rows if x['phase']=='clean' and x['mode']==mode]
            assert len(clean)==6
            [summary]=[x for x in days if x['k']==k and x['mode']==mode]
            for col,stat,op in [('ttft','ttft',st.median),('wall','wall',st.median),('win','win',st.median),('dec','mean_dec',st.mean),('pp','mean_pp',st.mean)]:
                assert abs(float(summary[stat])-op(float(x[col]) for x in clean))<.001
            pct=sum(float(x['accepted']) for x in clean)*100/sum(float(x['drafted']) for x in clean)
            assert abs(float(summary['weighted_accept'])-pct)<.001
        for task in ('fox','fields','text'):
            pairs=[x for x in matched if x['k']==k and x['job']==task]
            assert len(pairs)==2 and {x['first'] for x in pairs}=={'0','2'}
            for pair in pairs:
                a,b=(next(x for x in rows if x['tag']==pair[field]) for field in ('ref','candidate'))
                assert a['mode']=='0' and b['mode']=='2' and b['reuse']=='2'
                for f in ('case','cached','uncached','id_hash','text_hash','generated','windows','drafted','accepted'):assert a[f]==b[f]
                delta=float(a['ttft'])-float(b['ttft'])
                assert abs(delta-float(pair['delta_ttft_ms']))<.001
                assert int(pair['generated'])==int(a['generated'])
                total=float(a['wall'])-float(b['wall'])
                assert abs(total-float(pair['delta_wall_ms']))<.001
                assert delta>0 and total>0
                nums.append(delta)
                wall.append(total)
    print("Paired median wall savings (ms)",st.median(wall))
    pairs=read('audit')
    assert len(pairs)==6 and sum(int(x['positions']) for x in pairs)==400
    assert all(x['common']==x['positions']==x['same_bits']==x['n']==x['m'] and not float(x['max']) and not int(x['bad_argmax']) for x in pairs)
    for order in ['AB','BA']:
        z=json.loads((base/'acceptance'/('main'+order+'.json')).read_text())
        checks=[x['comparison'] for x in z if 'comparison' in x]
        assert len(z)==10 and len(checks)==6
        assert all(x['first_diff_zero_based'] is None and x['same_logits'] and x['width']==248320 and not x['first_kl_lr'] and x['left_n']==x['right_n']==79 for x in checks)
    c={x['role']:x for x in read('cancel')}
    assert c['abort_prefill']['partial']=='True' and int(c['abort_prefill']['steps'])==0
    assert c['abort_decode']['early_close']=='True' and int(c['abort_decode']['steps'])<int(c['abort_decode']['expected_steps'])
    for name,reuse in [('check_prefill',0),('check_decode',2),('check_resume',2)]:
        row=c[name]
        assert row['mode']=='2' and int(row['reuse'])==reuse and row['same']==row['valid']=='True' and row['verifies']=='4'
    print('H13 selected mode PASS',len(nums),'pairs, TTFT savings (ms)',min(nums),st.median(nums),max(nums))
if __name__=='__main__':check()
