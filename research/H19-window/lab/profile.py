"""CUPTI kernel intervals from H16-decode with explicit H18/aux attribution."""
import os, csv, re, numpy as np
from pathlib import Path
from collections import Counter,defaultdict
L=Path(__file__).resolve().parents[1]
raw=L/'private/events'
if not raw.is_dir():raw=Path((L/'trace-path').read_text().strip())
def save(f,rows):
    with open(f,'w') as w:
        c=csv.DictWriter(w,fieldnames=rows[0].keys(),lineterminator='\n');c.writeheader();c.writerows(rows)
def analyze(file):
    lines=file.read_text().splitlines()
    for k in ('dropped','invalid','boundary_excluded','alloc_fail_process'):
        assert re.search(r'\b'+k+r'=0\b',lines[0])
    table={int(r['id']):r for r in csv.DictReader(lines[1:],delimiter='\t')}
    e=np.loadtxt(file.with_suffix('.events'),dtype='i8')
    e=e[np.argsort(e[:,1],kind='stable')]
    assert sum(int(x['calls']) for x in table.values())==len(e)
    def starts(pattern,col=1):
        return e[np.isin(e[:,0],[k for k,x in table.items() if pattern in x['kernel']]),col]
    b=starts('sm75tree5build',2)
    a=starts('_prepare_dflash_inputs_kernel')
    a=a[(a>b[0])&(a<b[-1])][1:]
    b=b[1:]
    n=len(b)-1
    assert len(a)==n
    t=e[(e[:,1]>=b[0])&(e[:,1]<b[-1])]
    ws=np.searchsorted(b,t[:,1],side='right')-1
    in_draft=t[:,1]>=a[ws]
    elapsed=(b[-1]-b[0])/n/1000
    start=b[0]
    end=b[-1]
    events=[]; names={};sums=Counter();calls=Counter()
    for (i,u,v),d in zip(t,in_draft):
        i=int(i)
        r=table[i]
        g=tuple(int(r['grid_'+x]) for x in 'xyz')
        v=min(end,v)
        name=r['kernel']
        key=('D' if d else 'V',i)
        names[key]=name,g
        events.extend([(int(u),1,key),(int(v),-1,key)])
        sums[key]+=v-u
        calls[key]+=1
    return n,elapsed,start,end,events,names,sums,calls

os.chdir(L/'data')
kernel_rows=[]; gaps=[]; overlaps=[]; devices=[]

def category(key,data):
    name,g=data
    if key[0]=='D':return 'draft'
    if 'dense19' in name and g[0]==7760:return 'lm_head'
    for m,c in [('upper19','HC_up'),('lower19','HC_down'),('score19','score'),('order19','lm_reorder')]:
        if m in name:return c
    if 'keep8_kernel' in name:return 'route'
    if 'qsa_select'  in name:return 'QSA_select'
    if 'splitKreduce' in name:return 'GDN_BA_reduction' if g[0]==1 else 'shared_reduction'
    for s,k in [('4coop','QSA_attn'),('qsa_merge_splitk','QSA_attn'),('reshape_and_cache','KV'),('hist_update','GDN_hist'),('prepare_terms','GDN_terms'),('layer_norm_fwd','GDN_norm'),('qsa','QSA_extra'),('mrope','RoPE'),('rope_gate','RoPE'),('RMSNorm','rmsnorm'),('act_and_mul','shared_act'),('dot_kernel','shared_gate'),('reduce_1Block','shared_gate'),('seppia','expert_cache'),('memcpy','copy'),('elementwise','pointwise'),('gather_kernel','gather')]:
        if s in name:return k
    if 'multiply15' in name or 'dense19' in name:
        return {384:'QKVZ',328:'QSA_projection',256:'Out'}.get(g[0],'P12-other')
    for s,k in [('local18','HC_down'),('up4','HC_up'),('head18','lm_head'),('orderH','lm_reorder'),
                ('hc_combine','HC_norm'),('nccl','SHM'),('NCCL','SHM'),('Gdn','GDN_extra'),
                ('topk','topk'),('argmax','argmax'),('merge10','join'),('rotary','RoPE')]:
        if s in name:return k
    if 'cutlass' in name:
        return {(8,970,1):'lm_head',(8,48,1):'QKVZ',(8,16,1):'Out',(8,8,1):'shared_down',(8,4,6):'shared_up',(8,41,1):'QSA_projection',(2,1,11):'GDN_BA'}.get(g,'other_gemm')
    for s,k in [('merge13','W13'),('grouped2','W2'),('keep8_kernel','route'),('gate16','route'),('qsa_select','select'),('score11','score'),('ipc_tp2','push'),('finishDelta','commit'),('verifyRows','GDN_verify'),('_Z4down','HC'),('_Z3up4','HC'),('fin6finish','HC'),('_hc_combine','HC'),('nccl','nccl'),('humming','outer_moe')]:
        if s in name:return k
    return 'other'
rows=[]
for file in sorted(raw.glob('*a*-000-fox-18-tp*-*.tsv')):
    if not file.name.startswith(('trace','candidate')):continue
    n,elapsed,start,end,events,names,sums,calls=analyze(file)
    cat={k:category(k,u) for k,u in names.items()}
    kernel_rows.extend([dict(tag=file.name.split('-tp')[0],rank=file.name.split('-tp')[1][0],phase=q[0],grid='x'.join(map(str,names[q][1])),name=names[q][0],calls=round(calls[q]/n,3),us=round(sums[q]/n/1000,3),category=cat[q]) for q in sums])
    active=Counter()
    gross,exposed,only,union,quiet=Counter(),Counter(),Counter(),Counter(),Counter()
    last=start
    tail='start'; gcount=Counter(); gsum=Counter(); gmax=Counter()
    for t,op,key in sorted(events):
        dt=t-last
        if dt>0:
            live={k for k in active if active[k]>0}
            if not live:
                q=(tail,cat[key])
                gcount[q]+=1;gsum[q]+=dt;gmax[q]=max(gmax[q],dt)
                quiet['gap_0_2us' if dt<2000 else ('gap_2_10us' if dt<10000 else 'gap_10plus')]+=dt
            else:
                for k in live:union[k]+=dt
                if len(live)==1:exposed[next(iter(live))]+=dt
                only['+'.join(sorted(live))]+=dt
        active[cat[key]]+=op
        assert active[cat[key]]>=0
        if op<0:tail=cat[key]
        last=t
    rid=file.name.split('-tp')[1][0]
    tag=file.name.split('-tp')[0]
    suffix=tag.removeprefix('trace').split('-')[0]
    m=file.parent/(file.name.split('-tp')[0]+'-tp'+rid+'.clk')
    t0,b0,t1,b1=map(int,m.read_text().split())
    offset=(b0+b1)//2-int(file.open().readline().split("cupti_start_ns=")[1].split()[0])
    if tag.startswith('trace'):
        tele=[r for r in csv.DictReader(open('telemetry-'+suffix+'.csv')) if int(r['gpu'])==1+int(rid) and start<=int(r['monotonic_ns'])+offset<end]
        assert tele
        devices.append(dict(test=suffix,rank=rid,windows=n,samples=len(tele),clock_diff_ns=abs(b1-b0),uncertainty_ns=max(t0,t1),**{c:round(np.mean([float(r[c]) for r in tele]),2) for c in ('util','mem_busy','MiB','sm_MHz','dram_MHz','tx_KBs','rx_KBs','link_width','gen','W','C')}))
    gaps.extend([dict(test=suffix,rank=rid,src=u,dst=v,count=round(gcount[u,v]/n,3),us=round(dt/1000/n,3),max_us=round(gmax[u,v]/1000,3)) for (u,v),dt in gsum.most_common()])
    overlaps.extend([dict(test=suffix,rank=rid,group=u,us=round(dt/1000/n,3)) for u,dt in only.most_common() if '+' in u])
    assert last==end and not sum(active.values()) and sum(only.values())+sum(quiet.values())==end-start
    for k,v in sums.items():gross[cat[k]]+=v
    for k in sorted([*gross,*quiet,'all','W13+W2']):
        allk=k=='all';gem=k=='W13+W2'
        span=sum(union[x] for x in ('W13','W2')) if gem else (end-start if allk else quiet.get(k,union[k]))
        alone=sum(exposed[x] for x in ('W13','W2')) if gem else (sum(only.values()) if allk else quiet.get(k,exposed[k]))
        rows.append(dict(tag=file.name.split('-tp')[0],rank=file.name.split('-tp')[1][0],n=n,category=k,period_us=round(elapsed,3),union_us=round(span/n/1000,3),exclusive_us=round(alone/n/1000,3)))
    if 'confirm512' in file.name and 'tp0' in file.name:
        print(quiet.most_common(),[(k,round(v/n/1e3)) for k,v in only.most_common(16)])
assert rows
save('exclusive.csv',rows)
save('kernels.csv',kernel_rows)

save('gaps.csv',gaps)
save('overlap.csv',overlaps)
save('devices.csv',devices)
