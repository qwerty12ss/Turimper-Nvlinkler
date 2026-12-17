"""Recalculate the comparisons without CUDA, weights or the private prompts."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
def table(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def near(x,y):
    assert abs(float(x)-y)<1e-5,(x,y)

def equality(name,expected):
    rows=table(name)
    for r in rows:
        n=int(r['positions'])
        assert n>0 and all(int(r[k])==n for k in ('n','m','common','same_bits'))
        for key in ('bad_argmax','changed_ids','changed_logits','max_abs','mean','p95','max'):
            assert float(r[key])==0
        if name=='full_kl':
            assert r['ids_equal']==r['text_equal']=='True'
    assert sum(int(r['positions']) for r in rows)==expected
    return rows

def short():
    rows=table('short')
    lookup={r['tag']:r for r in rows}
    assert len(lookup)==len(rows)
    pairs=table('pairs')
    assert len(pairs)==36
    for p in pairs:
        a,b=[lookup[p[key]] for key in ('H14','candidate')]
        assert a['mode']=='10' and b['mode']==p['mode']
        assert a['phase']==b['phase']=='clean'
        assert a['id_hash']==b['id_hash'] and a['text_hash']==b['text_hash']
        assert a['cached']==b['cached']!='0'
        for key in ('ttft','prefill','decode','visible','wall'):
            near(p[key+'_saved_ms'],1000*(float(a[key+'_s'])-float(b[key+'_s'])))
    for k in (128,256,512):
        f='f'+str(k)
        chosen=[r for r in rows if r['tag'].startswith(f+'-')]
        assert len(chosen)==8 and len({r['id_hash'] for r in chosen})==1
        for r in chosen:
            assert int(r['prompt'])==k*1024 and r['image_tokens']=='1024'
            assert r['answer_ok']=='True' and not float(r['preemptions']) and not int(r['mismatch'])
            if r['cached']!='0':
                assert int(r['uncached'])=={128:2048,256:1792,512:1280}[k]
                assert r['quick14']=='2' and (r['repair15']=='2')==(r['mode']=='18')
        diff=[float(p['ttft_saved_ms']) for p in pairs if p['test']==f]
        assert len(diff)==2 and min(diff)>0
        print(k,'K paired TTFT saved ms',round(median(diff),3))
    factor=[r for r in rows if r['tag'].startswith('factor512-')]
    assert len(factor)==32 and len(table('factor'))==40
    for p in table('factor'):
        i=int(p['block'])-1
        g={r['mode']:r for r in factor[4*i:4*i+4]}
        assert set(g)=={'10','15','17','18'}
        a,b=g[p['baseline']],g[p['variant']]
        assert a['cached']==b['cached']=='523008' and a['id_hash']==b['id_hash']
        for key in ('ttft','prefill','visible','wall'):
            near(p[key+'_ms'],1000*(float(a[key+'_s'])-float(b[key+'_s'])))
    checks=[r for r in rows if r['phase']=='verify']
    assert len(checks)==3 and all(r['verifies']=='4' and r['repair15']=='2' for r in checks)
    shadow=table('shadow')
    assert len(shadow)==12 and sum(int(r['local_keys']) for r in shadow)==51937280
    for r in shadow:
        n=int(lookup[r['tag']]['uncached'])
        assert int(r['local_keys'])==((n+31)//32)*16*10*512
        assert r['layers']=='10' and r['mismatches']=='0' and r['order']=='2'
    assert len(equality('short_kl',786))==12

def acceptance():
    rows=table('requests')
    assert len(rows)==18
    cases={(str(k),t) for k in [256,512] for t in ('guide','print','scene')}
    def index(data):
        result={(r['k'],r['task']):r for r in data}
        assert set(result)==cases and len(data)==6
        return result
    cold=index([r for r in rows if r['phase']=='cold'])
    a,b=[index([r for r in rows if r['phase']=='warm' and r['engine']==label])
         for label in ('H14','H15')]
    kl=index(equality('full_kl',47229))
    rep=index(table('repetition'))
    deltas=index(table('deltas'))
    bins=table('accepted')
    assert sum(float(r['windows']) for r in b.values())==14864
    for case in sorted(cases):
        left,right=a[case],b[case]
        assert cold[case]['cached']==cold[case]['repair']==cold[case]['hit']=='0'
        for r in (cold[case],left,right):
            assert r['finish']=='stop' and int(r['prompt'])==int(r['k'])*1024 and r['image']=='1024'
            assert int(r['generated'])==int(kl[case]['positions'])==int(rep[case]['generated'])
            near(r['decode_tps'],(int(r['generated'])-1)/float(r['decode_s']))
            near(r['window_ms'],1000*float(r['decode_s'])/float(r['windows']))
            near(r['accepted_pct'],100*float(r['accepted'])/float(r['proposed']))
            near(r['prefill_tps'],float(r['remaining'])/float(r['prefill_s']))
            assert float(r['proposed'])==7*float(r['windows'])
        assert left['repair']==left['qsa_ranks']=='0'
        assert right['repair']==right['qsa_ranks']==right['quick']=='2'
        assert int(right['hit'])>0 and int(right['remaining'])=={'256':1792,'512':1280}[case[0]]
        for k in ('accepted','windows','proposed','cached','hit','reasoning_tokens'):
            assert left[k]==right[k]
        stages=[r for r in bins if (r['k'],r['task'])==case]
        for k in ('accepted','windows'):
            assert sum(int(r[k]) for r in stages)==float(right[k])
        for k in ('ttft_s','visible_stream','wall_s','prefill_s','decode_s'):
            ms=(float(left[k])-float(right[k]))*1000
            assert abs(float(deltas[case][k+'_saved_ms'])-ms)<0.00006
        assert rep[case]['identical_runs']=='5' and all(len(rep[case][k])==64 for k in
            ('ids_sha256','answer_sha256','sequence_sha256','request_sha256','image_sha256','input_sha256'))
    for key in ('ttft_s','visible_stream','wall_s','prefill_s','decode_s'):
        x,y=[sum(float(r[key]) for r in group.values()) for group in (a,b)]
        print(key,round(x,4),round(y,4),'saved %',round(100*(1-y/x),4))
    quality=index(table('quality'))
    for key,num in [('raw',91),('review',95),('possible',96)]:
        assert sum(int(r[key]) for r in quality.values())==num

def profiles():
    for r in table('timeline'):
        assert abs(float(r['ms'])-float(r['union_ms'])-float(r['no_kernel_ms']))<0.00003
    for r in table('windows'):
        near(r['total_us'],sum(float(r[k+'_us']) for k in
             ('prepare','target_to_verify','commit','update','draft_to_build')))
    for rank in [0,1]:
        group=[r for r in table('cache') if int(r['rank'])==rank]
        assert len(group)==40 and sum(int(r['capacity']) for r in group)==6912
        assert sum(int(r['fp8']) for r in group)==7168
        assert all(0<=int(r['optimal'])<=int(r['lru']) for r in group)
    for name in ('sessions','sessions15'):
        rows=table(name)
        assert len(rows)==11 and all(r['input_equal']==r['output_equal']=='True' for r in rows)
        assert all((int(r['covered'])>0)==(r['test'] in ('again_a','return_a','return_b')) for r in rows)
    checks=table('cancel')
    assert len(checks)==5 and all(r['idle']=='True' and r['mismatch']=='0' for r in checks)
    assert all(r['ids_equal']=='True' for r in checks if not r['test'].startswith('abort'))
    cpu=table('hash')
    assert len(cpu)==60 and all(float(r['saved_ms'])>0 for r in cpu)
    for r in cpu:
        near(r['saved_ms'],float(r['python_ms'])-float(r['native_ms']))
    phase=table('accepted')
    budgets=table('budget')
    for r in budgets:
        if r['group']!='all' or r['previous_accepted']!='any':
            continue
        seg=[d for d in phase if d['section']==r['phase']]
        n=sum(int(d['windows']) for d in seg)
        assert n==int(r['windows'])
        total=sum(int(d['accepted']) for d in seg)+n
        best=sum(int(d['accepted_'+str(i)])*min(int(r['k'])+1,i+1) for d in seg for i in range(8))
        assert total==int(r['original_tokens']) and best==int(r['kept_at_most'])
        near(r['min_saving_pct'],100*(1-best/total))
    assert len(table('ncu_r6'))==12
    assert len(table('ncu_repair'))==2
    for r in table('ncu_repair'):
        assert int(float(r['regs']))==39
    for r in table('hardware'):
        if r['usable']=='True':
            assert float(r['coverage_pct'])>=95 and int(r['samples'])>=10
    for r in table('hardware_median'):
        assert int(r['ranks']) in (1,2) and int(r['n'])>=int(r['ranks'])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    config=json.loads((ROOT/'selected.json').read_text())
    assert config['base_commit']=='c14ce7f' and not config['deployed']
    assert config['mode13']['repair15'] and config['mode13']['tail15']
    assert len(table('history'))==18 and len(table('scan'))==190
    short()
    acceptance()
    profiles()
    print('H15 checks passed')
