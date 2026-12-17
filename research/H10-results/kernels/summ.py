from pathlib import Path
import numpy as np,json,csv,os,sys,statistics
top=Path(__file__).parent.resolve()
res=top/'results'
def rows(tag):
    out=[]
    for f in sorted(res.glob('cold'+tag+'/*-core-L/verified.json')):
        o=json.loads(f.read_text());k=o['k'];t=o['task']
        a=json.loads((f.parent/(t+'.json')).read_text())
        audit=res/f'audit{tag}-{k}-L.json'
        path=res/'coldH9'/f.parent.name
        if not (path/(t+'.json')).exists():continue
        ref=json.loads((path/(t+'.json')).read_text())
        assert all(ref[j]==a[j] for j in ('input_sha256','request_sha256','image_sha256','prompt','image','effort','request_limit'))
        assert a['image']==1024 and a['prompt']==1024*k and o['cached']==0
        assert a['proposed']==7*a['windows']
        left=(path/(t+'.hashes')).read_bytes();right=(f.parent/(t+'.hashes')).read_bytes()
        common=next((i//16 for i in range(0,min(len(left),len(right)),16) if left[i:i+16]!=right[i:i+16]),min(len(left),len(right))//16)
        u=a['usage']; meters=a['metrics']
        r=dict(tag=tag,k=k,task=t,input=a['prompt'],image=a['image'],n=a['generated'],finish=a['finish'],reasoning=a['reasoning_tokens'],same_ids=(left==right),common=common)
        r.update({i:round(float(a[i]),7) for i in ['prefill_tps','decode_tps','window_ms','accepted_pct','accepted','proposed','windows','prefill_s','decode_s','ttft_s','wall_s']})
        r.update({i+'_delta_pct':round(100*(a[i]/ref[i]-1),5) for i in ['prefill_tps','decode_tps','window_ms']})
        r.update(acceptance_pp=round(a['accepted_pct']-ref['accepted_pct'],5))
        n=[int(a['windows'])]+[int(meters.get('spec_decode_num_accepted_tokens_per_pos_total:'+str(j),0)) for j in range(7)]+[0]
        if sum(n[1:])==int(a['accepted']):r.update({'a'+str(i):n[i]-n[i+1] for i in range(8)})
        if audit.exists():
            b=json.loads(audit.read_text())
            r.update({i:b[i] for i in ('ref_windows','arm_windows','cold_matches_audit','ref_top1_errors','arm_top1_errors','positions','bitdiff','changed_positions','mean_kl','max_kl','max_logit')})
        out.append(r)
    return out
def save(p,ls):
    if not ls:return
    with open(top/(p+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(i for x in ls for i in x)))
        w.writeheader();w.writerows(ls)
def bus():
    samples=[]
    with (top/'bus.csv').open() as f:
        for i in csv.DictReader(f):
            if i.get('used_MiB') and i['rx_KBs'] and i['tx_KBs']:samples.append(i)
    for_gpu={g:[v for v in samples if v['gpu']==str(g)] for g in (3,4)}
    out=[]
    for f in sorted(res.glob('*/*-core-L/verified.json')):
        o=json.loads(f.read_text());k=o['k'];t=o['task']
        a=json.loads((f.parent/(t+'.json')).read_text());ts=a['start_epoch'];dt=a['ttft_s'];wall=a['wall_s']
        for g in (3,4):
            for phase,l,h in [('pp',ts+.25,ts+dt-.4),('dec',ts+dt+.18,ts+wall-.15),('after',ts+wall+.15,ts+wall+1.05)]:
                ls=[v for v in for_gpu[g] if l<float(v['epoch'])<h]
                if not ls:continue
                tm=np.array([float(i['epoch']) for i in ls])
                weights=np.diff(np.r_[l,(tm[1:]+tm[:-1])*.5,h])
                r=dict(tag=f.parent.parent.name,k=k,gpu=g,phase=phase,seconds=round(h-l,4),n=len(ls),max_gap_ms=round(1000*max(np.diff(np.r_[l,tm,h])),2))
                for key in ['rx_KBs','tx_KBs','gen','lanes','power_W','core_C','sm_MHz','mem_MHz','used_MiB']:
                    x=np.array([float(i[key]) for i in ls])
                    r[key]=round(np.average(x,weights=weights),3)
                    if key in ['rx_KBs','tx_KBs','power_W','core_C','sm_MHz','used_MiB']:
                        r[key+'_med']=round(np.median(x),2);r[key+'_p95']=round(np.percentile(x,95),2)
                out.append(r)
                if phase=='dec' and 'cold' in r['tag']:print('PCIE',r['tag'],k,g,len(ls),*[round(r[i],2) for i in ('rx_KBs','tx_KBs','gen','lanes','sm_MHz','power_W')])
    save('pcie_nvml',out)
if __name__=='__main__':
    combined=[]
    for tag in sorted(i.name[4:] for i in res.glob('cold*') if i.is_dir()):
        r=rows(tag);combined+=r
        for line in r:
            print(*(line.get(i,'—') for i in ('tag','k','prefill_tps','decode_tps','window_ms','accepted_pct','same_ids','positions','bitdiff','mean_kl')))
    save('all',combined)
    if 'bus' in sys.argv:bus()
