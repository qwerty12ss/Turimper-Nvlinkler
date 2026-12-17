"""Aggregate completed measurements. Only reference-independent numbers and task labels leave the lab."""
from pathlib import Path
import csv, json, statistics, sys
HERE=Path(__file__).resolve().parent
def obj(path):
    return json.loads(path.read_text())
def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))
def save(path,data):
    if not data:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def run(lab,dest):
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/'sessions.csv',rows(lab/'sessions.csv'))
    items={}; recordings=[]; audits=[]; scores=rows(lab/'quality.csv')
    save(dest/'quality.csv',scores)
    for f in sorted((lab/'results').glob('*/row.json')):
        r=obj(f)
        k,t,arm,phase=[r[x] for x in ('k','task','engine','phase')]
        raw=obj(f.parent/(t+'.json'))
        assert r['prompt']==1024*k and r['image']==1024 and r['finish']=='stop'
        assert raw['matched_ids'] and raw['request_limit'] is None and raw['effort']=='high'
        assert raw['metrics'].get('num_preemptions_total',0)==0
        assert r['graph']==('V' if arm=='H14' else 'S')
        assert r['draft']==r['policy']==r['arm']==2 and r['clean']
        assert r['enabled']==(arm=='H14')
        if phase in ('cold','prime'):
            assert r['cached']==r['hit']==0
            if arm=='H14':assert min(r['gdn'])>0 and min(r['hc'])>0
        if phase=='warm':
            assert r['cached']>0
            if arm=='H14':assert r['hit']>0 and r['quick']==2
        if phase=='audit':
            # Exclude timing rates affected by diagnostic copies.
            keys=('k','task','engine','graph','prompt','image','generated','cached','enabled','hit','quick','accepted','proposed','windows','finish')
            audits.append({q:r[q] for q in keys})
            continue
        r['visible_s']=raw['visible_stream']
        r['remaining']=r['prompt']-r['cached']
        keys=('k','task','engine','phase','graph','prompt','image','generated','reasoning_tokens','cached','remaining','enabled','hit','quick','encoder_ms','ttft_s','visible_s','prefill_s','prefill_tps','decode_s','decode_tps','window_ms','accepted','proposed','accepted_pct','windows','wall_s','finish')
        recordings.append({q:r[q] for q in keys})
        items[k,t,arm,phase]=(r,raw,f.parent)
    save(dest/'requests.csv',recordings)
    save(dest/'audits.csv',audits)
    result=[];klds=[]
    for k in (256,512):
        for t in ('guide','print','scene'):
            kl=lab/f'kl-{k}-{t}.json'
            if not kl.exists():continue
            d=obj(kl)
            klds.append({x:d[x] for x in ('k','task','cached13','cached14','n','m','common','positions','same_bits','bad_argmax','changed_ids','changed_logits','max_abs','mean','p95','max','cold_equal','replay13','replay14')})
            if not all((k,t,a,c) in items for a in ('H13','H14') for c in ('cold','warm')):continue
            score=[r for r in scores if int(r['k'])==k and r['task']==t]
            if len(score)!=2:continue
            z=dict(k=k,task=t)
            compare=[];texts=[];inputs=[]
            for arm in ['H13','H14']:
                suffix=arm[-2:]
                c=items[k,t,arm,'cold'][0]
                w=items[k,t,arm,'warm'][0]
                for phase in ('cold','warm','prime','audit'):
                    if phase=='audit':
                        folder=lab/'results'/f'{arm}-{k}-{t}-audit'
                        compare.append((folder/'ids.json').read_bytes())
                        texts.append((folder/(t+'.txt')).read_bytes())
                        raw=obj(folder/(t+'.json'))
                        inputs.append(tuple(raw[field] for field in ('input_sha256','request_sha256','image_sha256')))
                        continue
                    if (k,t,arm,phase) not in items:continue
                    r,raw,folder=items[k,t,arm,phase]
                    compare.append((folder/'ids.json').read_bytes())
                    texts.append((folder/(t+'.txt')).read_bytes())
                    inputs.append(tuple(raw[field] for field in ('input_sha256','request_sha256','image_sha256')))
                q,=[r for r in score if r['engine']==arm]
                z.update({name+suffix:value for name,value in dict(
                    cold_pp=c['prefill_tps'],cold_s=c['prefill_s'],cold_ttft=c['ttft_s'],
                    cold_decode=c['decode_tps'],cold_window_ms=c['window_ms'],
                    warm_ttft=w['ttft_s'],warm_visible=w['visible_s'],cached=w['cached'],
                    reused=w['hit'],encoder_ms=w['encoder_ms'],warm_decode=w['decode_tps'],
                    warm_window_ms=w['window_ms'],accept=w['accepted_pct'],generated=w['generated'],
                    warm_wall_s=w['wall_s'],raw=int(q['raw']),review=int(q['review'])).items()})
            z['same_input']=len(set(inputs))==1
            z['same_ids']=len(set(compare))==1
            z['same_answer']=len(set(texts))==1
            z['warm_saved_ms']=1000*(z['warm_ttft13']-z['warm_ttft14'])
            z['gain_pp']=100*(z['cold_pp14']/z['cold_pp13']-1)
            z['gain_decode']=100*(z['warm_decode14']/z['warm_decode13']-1)
            z['kl']=d['mean']
            result.append(z)
    save(dest/'kld.csv',klds)
    save(dest/'pairs.csv',result)
    for r in result:
        print(r['k'],r['task'],*(round(r[q],4) for q in ('warm_ttft13','warm_ttft14','warm_saved_ms','gain_pp','gain_decode')),r['same_ids'],r['same_answer'],r['kl'])
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
