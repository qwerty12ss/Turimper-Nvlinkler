"""Verify the frozen local H14 acceptance without weights, GPU, logs, private texts or keys."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
TASKS = {(k,t) for k in ('256','512') for t in ('guide','print','scene')}
ARMS = ('H13','H14')


def read(table):
    with (ROOT/'acceptance'/f'{table}.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def indexed(name, *keys):
    data = read(name)
    result = {tuple(r[k] for k in keys):r for r in data}
    assert len(result)==len(data), ('duplicate', name)
    return result


def near(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-8), (a,b)


def config():
    v = json.loads((ROOT/'selected.json').read_text())
    assert v['base_commit']=='d7c39d9' and v['name']=='H14'
    assert v['status'] in {'candidate','local-primary'} and not v['deployed']
    assert v['tp']==v['apc13-mode']==2 and v['apc'] and v['max_num_seqs']==1
    assert v['mode13']==dict(mode=2,variant=10,quick=True,duo=True,fast_plan=True,
                              trace=False,verify=False,q14='01',hc14=2,gdn14='packed')
    assert v['which6_by_context']=={'128':'U','256':'V','512':'V'}
    assert v['policy12']==138 and v['active7_mode']=='L' and v['draft_mode']==3
    assert v['decode_slots_per_rank']==6912 and v['prefill_slots_per_rank']==7168
    assert v['tokenizer_cache']==dict(scope='signed-session-v1',max_bytes=24<<20,ttl_s=180,
                                      unverified='bypass')
    manifest = json.loads((ROOT/'overlay.json').read_text())
    assert len(manifest)==23
    patch = (ROOT/'engine.patch').read_text().splitlines()
    for path, entry in manifest.items():
        if 'source' in entry:
            assert hashlib.sha256((ROOT/entry['source']).read_bytes()).hexdigest()==entry['after']
        else:
            assert '--- a/'+path in patch and '+++ b/'+path in patch
    graphs = indexed('captures','graph')
    assert set(k for k, in graphs)==set('ABSbsUV')
    for (key,),rec in graphs.items():
        assert int(rec['w13_per_capture'])==38 and int(rec['captures'])==2
        assert int(rec['ple_per_capture'])==(key in ('U','V'))
    libs = indexed('rebuild','file')
    assert set(m for m, in libs)==set('route14 pair16 qsa14_01 qsa14_10 qsa14_11 pipeline12c pipeline14'.split())
    for r in libs.values():
        assert r['original_SASS']==r['rebuilt_SASS']!=hashlib.sha256(b'').hexdigest()
    return v['status']


def isolation():
    new = {'first_a','first_b','other_user'}
    warm = {'again_a','return_a','return_b'}
    bypass = {'missing','bad_signature','expired','unsigned','bad_salt'}
    data = indexed('sessions','test')
    assert {t for t, in data}==new|warm|bypass
    for (t,),r in data.items():
        assert r['input_equal']==r['output_equal']=='True' and int(r['generated'])>0
        assert int(r['enabled'])==(t not in bypass)
        assert (int(r['covered'])>0)==(t in warm)
        if t not in bypass:
            assert (int(r['cached'])>0)==(t in warm)


def check_six():
    pairs = indexed('pairs','k','task')
    kl = indexed('kld','k','task')
    quality = indexed('quality','k','task','engine')
    audits = indexed('audits','k','task','engine')
    runs = indexed('requests','k','task','engine','phase')
    assert set(pairs)==set(kl)==TASKS
    expected = {(k,t,a) for k,t in TASKS for a in ARMS}
    assert set(quality)==set(audits)==expected
    required = {(*q,phase) for q in expected for phase in ('cold','warm')}
    assert set(runs)-required in (set(),{('256','guide',a,'prime') for a in ARMS})
    assert required<=set(runs)
    count = raw = review = 0
    for (k,t),d in pairs.items():
        j = kl[k,t]
        assert all(d[k]=='True' for k in ('same_ids','same_input','same_answer'))
        assert all(j[k]=='True' for k in ('cold_equal','replay13','replay14'))
        length = int(j['positions'])
        assert length>0 and all(int(j[x])==length for x in ('same_bits','common','n','m'))
        assert all(float(j[x])==0 for x in ('bad_argmax','changed_ids','changed_logits','max_abs','mean','p95','max'))
        assert float(d['kl'])==0 and int(d['cached13'])==int(d['cached14'])>0
        count += length
        signatures = set()
        scores = set()
        for arm in ARMS:
            key = (k,t,arm)
            suffix = arm[-2:]
            grade = quality[key]
            scores.add(tuple(grade[x] for x in ('raw','review','possible','failed','review_failed')))
            assert int(grade['possible'])==16
            assert int(grade['raw'])==16-len(grade['failed'].split())
            assert int(grade['review'])==16-len(grade['review_failed'].split())
            for field in ('raw','review'):
                assert grade[field]==d[field+suffix]
            for ph in ('cold','warm','audit','prime'):
                if ph=='prime' and (*key,ph) not in runs:
                    continue
                r = audits[key] if ph=='audit' else runs[*key,ph]
                assert r['finish']=='stop' and int(r['generated'])==length
                assert int(r['image'])==1024 and int(r['prompt'])==1024*int(k)
                assert r['graph']==('V' if arm=='H14' else 'S')
                assert int(r['enabled'])==(arm=='H14')
                hot = ph in ('warm','audit')
                assert int(r['cached'])==(int(d['cached'+suffix]) if hot else 0)
                assert (int(r['hit'])>0)==(hot and arm=='H14')
                assert int(r['quick'])==(2 if hot and arm=='H14' else 0)
                signatures.add(tuple(r[f] for f in ('windows','proposed','accepted')))
                near(r['proposed'],7*float(r['windows']))
                if ph=='audit':
                    assert r['cached']==j['cached'+suffix]
                    continue
                assert 0<float(r['ttft_s'])<=float(r['visible_s'])<=float(r['wall_s'])
                assert int(r['remaining'])==int(r['prompt'])-int(r['cached'])
                near(r['prefill_tps'],int(r['remaining'])/float(r['prefill_s']))
                near(r['decode_tps'],(length-1)/float(r['decode_s']))
                near(r['window_ms'],1000*float(r['decode_s'])/float(r['windows']))
                near(r['accepted_pct'],100*float(r['accepted'])/float(r['proposed']))
                if ph=='prime':
                    continue
                columns = dict(cold_pp='prefill_tps',cold_s='prefill_s',cold_ttft='ttft_s',
                               cold_decode='decode_tps',cold_window_ms='window_ms') if ph=='cold' else dict(
                    warm_ttft='ttft_s',warm_visible='visible_s',warm_decode='decode_tps',
                    warm_window_ms='window_ms',warm_wall_s='wall_s',accept='accepted_pct',
                    reused='hit',encoder_ms='encoder_ms',generated='generated',cached='cached')
                for target,source in columns.items():
                    near(d[target+suffix],r[source])
        assert len(signatures)==len(scores)==1,(k,t,signatures,scores)
        raw+=int(d['raw14'])
        review+=int(d['review14'])
        near(d['warm_saved_ms'],1000*(float(d['warm_ttft13'])-float(d['warm_ttft14'])))
        for gain,col in [('gain_pp','cold_pp'),('gain_decode','warm_decode')]:
            near(d[gain],100*(float(d[col+'14'])/float(d[col+'13'])-1))
    print(len(runs),'unprofiled requests,',len(audits),'audits,',count,'paired full distributions')
    print(f'Quality unchanged. Frozen {raw}/96, reviewed {review}/96. KL(H13 || H14) = 0.')
    for k in ('256','512','all'):
        rows = [r for (q,_),r in pairs.items() if q==k or k=='all']
        t = [float(r['warm_saved_ms']) for r in rows]
        print(k,'warm TTFT wins',sum(x>0 for x in t),'/',len(t),'median delta ms',round(median(t),2))
    return pairs


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    status = config()
    isolation()
    check_six()
    print('H14',status,'PASS')
