from pathlib import Path
import os,json,statistics as st,csv,sys
from collections import defaultdict
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def store(name,rows):
 if rows:
    with open(root/(name+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
baseline=Path(os.environ['lab10'])
trial=Path(os.environ['lab'])
modes={'H10':baseline,'STATIC':trial}
cases=[(128,'jsonedit'),(256,'scene'),(512,'guide')]
meas='prefill_tps decode_tps window_ms accepted_pct accepted proposed windows generated ttft_s wall_s prefill_s decode_s'.split()
cold=[]; audits=[]; tele=[];summary=[];intervals={};alloc=[];bycase={}
complete='--partial' not in sys.argv
for k,t in cases:
 key=f'{k}-{t}'
 base=baseline/'results'/'H10'/key
 h=read(base/'cold1'/(t+'.json'))
 ids=(base/'cold1'/(t+'.hashes')).read_bytes()
 for tag,lab in modes.items():
    records=[]
    folder=lab/'results'/tag/key
    for i in [1,2,3]:
        rep=f'cold{i}';p=folder/rep
        if not complete and not (p/'verified.json').exists():continue
        info=read(p/'verified.json')
        j=read(p/(t+'.json'))
        assert info['cached']==0 and j['finish']=='stop' and j['matched_ids'] and j['request_limit'] is None
        assert j['prompt']==k*1024 and j['image']==1024
        assert all(j[x]==h[x] for x in 'request_sha256 input_sha256 image_sha256 generated answer_sha256 effort'.split())
        assert (p/(t+'.hashes')).read_bytes()==ids and len(ids)==j['generated']*16
        b=j['start_epoch']
        intervals[f'{t}-{tag}_{key}_{rep}']=(tag,k,t,i,b,b+j['ttft_s'],b+j['wall_s'])
        row=dict(k=k,task=t,tag=tag,graph=info['mode'],rep=i,context=j['context'],input=j['prompt'],image=j['image'],cached=0,ids_equal=1,**{x:j[x] for x in meas})
        records.append(row);cold.append(row)
    if records:
        med=dict(k=k,task=t,tag=tag,graph=records[0]['graph'],n=len(records))
        for x in meas:
            vals=[r[x] for r in records];med[x]=st.median(vals)
            if x in meas[:3]:
                med[x+'_min']=min(vals);med[x+'_max']=max(vals)
        bycase[(tag,k)]=med
 if ('STATIC',k) in bycase:
    a=bycase['H10',k];b=bycase['STATIC',k]
    for x in meas[:3]:b['delta_'+x+'_pct']=100*(b[x]/a[x]-1);a['delta_'+x+'_pct']=0
    summary.extend([a,b])
    print(k,b['n'],[(x,round(a[x],3),round(b[x],3),round(b['delta_'+x+'_pct'],3)) for x in meas[:3]],round(b['accepted_pct'],4))
 dest=trial/'results'/'STATIC'/key
 if complete or (dest/'audit.json').exists():
    a=read(dest/'audit.json')
    assert all(a[x] for x in ('same_ids','cold_repeat','audit_cold'))
    assert a['unresolved']==a['top1_errors']==a['bitdiff']==a['mean_kl']==0
    assert a['positions']==h['generated']-1
    assert (base/'logit.sha256rows').read_bytes()==(dest/'logit.sha256rows').read_bytes() and (base/'logit.sha256rows').stat().st_size==32*a['positions']
    aud=read(dest/'audit3'/'verified.json')
    audits.append(dict(cached=aud['cached'],**a))
for tag,lab in modes.items():
 obs=defaultdict(list)
 with open(lab/'bus.csv') as fp:
    for s in csv.DictReader(fp):
        if s['tag'] not in intervals or not s['used_MiB']:continue
        a,k,t,i,b,m,e=intervals[s['tag']]
        stamp=float(s['epoch']);stage='pp' if b+1<stamp<m-.18 else ('dec' if m+.18<stamp<e-.15 else '')
        if stage and tag==a:obs[k,t,i,int(s['gpu']),stage].append(s)
 for (k,t,i,g,stage),samples in sorted(obs.items()):
    mean=lambda name:st.mean(float(s[name]) for s in samples)
    peak=lambda name:max(float(s[name]) for s in samples)
    one=next(c for c in cold if (c['k'],c['rep'],c['tag'])==(k,i,tag))
    tele.append(dict(tag=tag,k=k,task=t,rep=i,gpu=g,stage=stage,n=len(samples),
            rx_MBs=mean('rx_KBs')/1000,tx_MBs=mean('tx_KBs')/1000,rx_MB_window=mean('rx_KBs')*one['window_ms']/1e6 if stage=='dec' else '',
            power_W=mean('power_W'),core_C=mean('core_C'),peak_C=peak('core_C'),sm_MHz=mean('sm_MHz'),mem_MHz=mean('mem_MHz'),
            max_vram_MiB=peak('used_MiB'),gen=min(int(s['gen']) for s in samples),width=min(int(s['lanes']) for s in samples)))
for g in [3,4]:
 f=Path(os.environ['eng'])/'state'/f'mem{g-3}.jsonl'
 for j in map(json.loads,f.read_text().splitlines()):
    alloc.append(dict(gpu=g,phase=j['phase'],**{x+'_MiB':j[x]/2**20 for x in ('total','free','allocated','reserved','max_alloc','max_reserved')},retries=j['retries'],oom=j['oom']))
if complete:assert len(tele)==len(cold)*4==72 and len(audits)==3
for tag in modes:
 for k,t in cases:
    sub=[r for r in tele if r['tag']==tag and r['stage']=='dec' and r['k']==k]
    if sub:print(tag,k,'rx MB/window SM MHz maxUsed MiB',*(round(st.median(r[x] for r in sub),3) for x in ('rx_MB_window','sm_MHz','max_vram_MiB')))
for name,data in [('runs',cold),('comparison',summary),('audit',audits),('telemetry',tele),('memory',alloc)]:store('static-'+name,data)
