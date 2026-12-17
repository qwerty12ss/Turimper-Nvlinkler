"""Latency and direct repeat check for the guarded dispatch after prefix caching."""
from pathlib import Path
import csv,statistics as st,math,sys,os,json
from diagnose import save,raw,kl,U,F
import states
def load(tag):
    p=U/'results'/tag
    if not (p/'done').exists():return []
    return list(map(json.loads,(p/'results.jsonl').read_text().splitlines()))
def median(g,name):return round(st.median(1000*float(x[name]) for x in g),4)
def stats(a):
    x=[1000*r['ttft_s'] for r in a]
    return [round(st.median(x),2),round(min(x),2),round(max(x),2)]
def check(p=False):
    mode=9979 if p else 5883
    cold='pcold' if p else 'entry'
    prefix='p' if p else ''
    logs=[];summary=[];comparison=[];anchors=[];entry=[]
    for k in (128,256,512):
        q=load(f'{cold}k{k}m{mode}')
        seq=load(f'{prefix}warmk{k}m{mode}')
        if not q:continue
        assert len(q)==3 and q[0]['cached']==0
        entry.append(dict(size_k=k,path=mode,cold_s=q[0]['prefill_s'],ttft_s=q[0]['ttft_s'],cached=q[1]['cached'],
                          ttft_warm_ms=median(q[1:],'ttft_s'),wall_s=q[0]['wall_s']))
        if not seq:continue
        a,b=[ [r for r in seq if r['pp20_request']==i] for i in [0,mode] ]
        assert len(a)==len(b)==12 and len(seq)==24
        assert all(r['cached']==q[1]['cached'] and r['prompt_ids_equal'] and r['image_tokens']==1024 and r['cache_safe'] and r['answer_ok'] and r['stopped'] for r in seq)
        assert len(set((x['id_hash'],x['text_hash']) for x in seq+q))==1
        for r in seq:
            logs.append({key:r[key] for key in ['tag','pp20_request','cached','prompt','prefill_s','queue_s','server_render_s','server_ttft_s','ttft_s','visible_s','wall_s','client_json_s','decode_tps','accepted_pct','window_ms','id_hash','text_hash']})
        blocks=[]
        for i in range(0,len(seq),4):
            part=seq[i:i+4]
            assert [r['pp20_request'] for r in part] in ([0,mode,mode,0],[mode,0,0,mode])
            blocks.append(median([r for r in part if r['pp20_request']],'ttft_s')-median([r for r in part if not r['pp20_request']],'ttft_s'))
        s=dict(size_k=k,pairs=len(a),cached=a[0]['cached'],cold_s=q[0]['prefill_s'])
        for col in ['ttft_s','server_ttft_s','prefill_s','server_render_s','queue_s','visible_s','wall_s']:
            name=col[:-2]+'_ms'
            x,y=[median(z,col) for z in [a,b]]
            s['old_'+name],s['new_'+name],s['delta_'+name]=x,y,round(y-x,4)
        s['median_block_delta_ms']=round(st.median(blocks),4)
        s['min_delta_ms']=round(min(blocks),4);s['max_delta_ms']=round(max(blocks),4)
        summary.append(s)
        print(k,'cold',round(q[0]['prefill_s'],4),'TTFT',stats(a),stats(b),'block deltas',[round(x,2) for x in blocks],flush=True)
        keys=[f'{prefix}tailk{k}m0',f'{prefix}tailk{k}m{mode}',f'{prefix}tailagaink{k}m{mode}']
        if not all(load(x) for x in keys):continue
        refs=[load(f'finalk{k}m0')[1]['tag']]+[load(x)[0]['tag'] for x in keys]
        for j,t in enumerate(refs):
            for other in refs[j+1:]:
                v=kl.compare(t,other)
                assert v['n']==v['m']==v['same_bits']==v['common']==v['positions'] and not v['bad_argmax'] and not v['max']
                comparison.append(v)
        direct=0;number=0
        for t in keys[1:]:
            path=F/'data'/f'{keys[0]}-vs-{t}.csv'
            with open(path) as f:
                for r in csv.DictReader(f):
                    assert r['bytes']==r['direct_bytes'] and not int(r['hash_errors']) and not int(r['byte_errors'])
                    direct+=int(r['bytes']);number+=int(r['tensors'])
        for rank in [0,1]:
            def record(tag):
                s=states.read(raw/tag/f'states{rank}.jsonl')
                assert s[-1]['done'] and not any('error' in r for r in s)
                return [(r['key'],r['shape'],r['dtype'],r['sha']) for r in s if 'key' in r]
            h=record(refs[0])
            assert len(h)>200 and all(h==record(tag) for tag in refs[1:])
        anchors.append(dict(size_k=k,tensors=number,bytes=direct,errors=0,comparisons=6,vectors=6*q[0]['generated'],kld_max=0))
        print(k,'bitwise',number,direct)
    for name,g in [('warm20',summary),('early',logs),('m2cold',entry),('m2vocab',comparison),('m2proof',anchors)]:
        save(F/'data'/f'{prefix}{name}.csv',g)
if __name__=='__main__':
    check()
    check(True)
