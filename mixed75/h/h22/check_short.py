from pathlib import Path
import os,json,csv,sys
import kl
D=Path(os.environ['W'])
def save(name,rows):
    with (D/'data'/name).open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
short=[];acc=[]
for k in (128,256,512):
    path=D/'results'/f'{sys.argv[1]}{k}'
    if not (path/'done').exists():continue
    rows=list(map(json.loads,(path/'results.jsonl').read_text().splitlines()))
    ctrl=json.loads((D.parent/'H17-draft/results'/f'ab{k}'/'results.jsonl').read_text().splitlines()[0])
    assert len(rows)>=5
    for i,r in enumerate(rows):
        assert r['id_hash']==ctrl['id_hash'] and r['text_hash']==ctrl['text_hash'] and r['answer_ok'] and r['stopped'] and r['image_tokens']==1024 and r['cache_safe'],(r['tag'],r['id_hash'])
        assert r['cached']==({128:129024,256:260352,512:523008}[k] if i else 0)
        if 'deep' in r['phase']:
            t=r['h22']
            assert t['rows']>0 and t['trained_windows']==t['windows']-2 and t['tokens']<=r['generated']
            assert t['source'] in ('session','empty') and t['norm_err']<.025
            if sys.argv[1]=="v" and "deep7" in r["phase"]:assert t["source"]==("session" if i in (7,14) else "empty"),(r["tag"],t["source"])
            if sys.argv[1] not in ('s','v'):
                assert t['source']==('session' if i in (7,14) else 'empty'),(r['tag'],t['source'])
                assert all(n>0 for n in t.get('modified',{}).values())
        if r['phase'].endswith('audit'):
            if r['phase']=='audit':base=r['tag']
            else:
                cmp=kl.compare(base,r['tag'])
                acc.append(cmp)
                print('KLD',base,r['tag'],cmp['same_bits'],cmp['max'],flush=True)
                assert cmp['same_bits']==cmp['positions']==r['generated']==cmp['n']==cmp['m'] and not cmp['max'] and not cmp['bad_argmax']
        r.update(prefill_tps=r['prefill_uncached_tps'],visible_stream=r['visible_s'],hit=r['hit_observed'],quick=r['quick14'],repair=r['repair15'],
                 encoder_ms=max([float(x[-1])for x in r['encoder14']] or [0.]))
        short.append({col:r.get(col) for col in ('tag','k','phase','cached','image_tokens','generated','prefill_s','prefill_tps','ttft_s','visible_stream','decode_s','decode_tps','window_ms','accepted_pct','windows','wall_s','encoder_ms','hit','quick','repair','id_hash','text_hash','answer_ok','stopped')})
    prefix='short' if sys.argv[1] in ('s','v') else sys.argv[1]+'-short'
    save(prefix+'-kl.csv',acc);save(prefix+'.csv',short)
print('validated',len(short),len(acc))
