"""Read CPU archives only. Run with python3 -B compute-calc.py and NumPy."""
import csv, json
from pathlib import Path
import numpy as np
from statistics import median
home=Path(__file__).resolve().parent
perf=home.parent/'qwen4-35b-sm75-tp2-20261204'/'performance'
mixed=home.parents[1]/'qwen4-fp8-sm75-tp2'/'mixed75'
profile=mixed/'h/h9/results/profile'
trials=perf/'tp2-H10-combo-1215/results/H10'
legacy=perf/'weicj-fp8-repeat-tp2-20261211'
def load(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))
def save(name,lines):
    with (home/('compute-'+name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=lines[0].keys())
        w.writeheader()
        for r in lines:
            w.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in r.items()})
baseline={int(r['group']):r for r in load(mixed/'h/h10/results/overall.csv')
          if r['tag']=='H10' and r['group'].isnumeric()}
def classify(a):
    s,g,r=a['name'],a['grid'],a['region']
    if a['phase']=='dec':
        if r=='GDN':
            if g=='8x48x1' and 'cutlass' in s:return 'qkvz'
            if g=='8x16x1' and 'cutlass' in s:return 'out'
            if g=='2x1x11' and 'cutlass' in s:return 'ba'
            if g=='1x1x1' and 'splitKreduce' in s:return 'ba_reduce'
            if s.startswith('verifyRows'):return 'verifyRows'
            if s=='hist_update':return 'gdn_hist'
        if r=='MoE':
            for n in ('mix13','mix2','join64','sum8'):
                if s.startswith(n):return n
            if 'topkGating<8, 256' in s:return 'router_softmax'
            if g=='8x2x8' and 'cutlass' in s:return 'router_proj'
            if g=='8x1x1' and 'splitKreduce' in s:return 'router_reduce'
            if g=='64x1x1' and 'act_and_mul_kernel' in s:return 'silu64'
        if r=='HC':
            for pat,name in [('down<','down'),('up<','up'),('finish_down<','finish'),('_hc_combine_norm','combine_norm')]:
                if s.startswith(pat):return 'hc_'+name
    if a['phase']=='pp':
        if r=='GDN' and 'gdn_forward_kernel' in s:return 'gdn_scan'
        if r=='HC':
            if s=='_hc_gate_mix_kernel':return 'hc_gate'
            if s=='_hc_combine_norm_kernel':return 'hc_norm'
            if g.startswith('64x') and 'gemm' in s:return 'hc_proj_up'
        if r=='MoE':
            if 'humming<MmaOpClass, Shape<0u, 512u, 2048u>' in s:return 'humming_w13'
            if 'humming<MmaOpClass, Shape<0u, 2048u, 256u>' in s:return 'humming_w2'
            if s=='moe_fused_mul_sum_kernel':return 'fp8_sum'
p=[]
for k in (128,256,512):
    rows=load(profile/f'kernel_stages{k}.csv')
    for phase in ('dec','pp'):
        part=[r for r in rows if r['phase']==phase and classify(r)]
        for op in sorted(set(map(classify,part))):
            a=[r for r in part if classify(r)==op]
            def agg(gpu,field):return sum(float(r[field]) for r in a if int(r['gpu'])==gpu)
            vals=[1000*agg(g,'ms_per_step') for g in (3,4)]
            assert min(vals)>0,(phase,op,k)
            counts=[agg(g,'calls') for g in (3,4)]
            assert min(counts)==max(counts)
            avg=1000*sum(agg(g,'total_ms') for g in (3,4))/sum(counts)
            p.append(dict(k=k,phase=phase,op=op,us_gpu3=vals[0],us_gpu4=vals[1],us_per_step=median(vals),
                          us_per_call=avg,calls_per_rank=int(counts[0]),calls_per_step=median(vals)/avg))
save('stages',p)
# Counterfactual of the active mask. Original 4,096-token chunks, activation order intentionally unavailable.
mask=np.zeros((40,256),dtype=bool)
for l,ids in enumerate(json.loads((mixed/'mask30.json').read_text())):
    mask[l,ids]=True
assert mask.sum()==3072 and not mask[0].any() and not mask[-1].any()
ratios=[]
for k in (256,512):
    for task in ('guide','print','scene'):
        folder=legacy/f'B{k}_{task}_1'
        old=json.loads((folder/(task+'.json')).read_text())
        ref=json.loads((trials/f'{k}-{task}'/'cold1'/(task+'.json')).read_text())
        assert all(old[key]==ref[key] for key in ('request_sha256','input_sha256','image_sha256'))
        a=np.load(folder/'counts0.npz',allow_pickle=False)['counts'].astype(np.int32)
        assert np.array_equal(a,np.load(folder/'counts1.npz',allow_pickle=False)['counts'])
        assert a.shape==(k//4,40,256) and (a.sum(axis=-1)==4096*8).all()
        live=a*(~mask)
        placeholder=(a*mask).sum(axis=-1)
        assert (live.sum(axis=-1)>0).all()
        first=(live>0).argmax(axis=-1)[...,None]
        now=live.copy()
        np.put_along_axis(now,first,np.take_along_axis(now,first,axis=-1)+placeholder[...,None],axis=-1)
        assert np.array_equal(now.sum(-1),a.sum(-1))
        count=lambda z:int(((z+63)//64).sum())
        ratios.append(dict(k=k,task=task,rank_equal=True,request_match=True,chunk=4096,
            routes=int(a.sum()),placeholder_routes=int(placeholder.sum()),placeholder_pct=100*placeholder.sum()/a.sum(),
            mean_per_inner_layer=float(placeholder[:,1:39].mean()),tiles_before=count(now),tiles_after=count(live),
            tile_reduction_pct=100*(1-count(live)/count(now))))
save('mask',ratios)
# Conditional performance model, not benchmark results.
scenarios=[]
for k,b in sorted(baseline.items()):
    x={r['op']:r['us_per_step'] for r in p if r['k']==k}
    for name,val,lo,hi in (
        ('overlap_ba',x['ba']+x['ba_reduce'],.25,.60),
        ('router',x['router_softmax']+x['join64'],.10,.25),
        ('sum8',x['sum8'],.10,.25),
        ('hc_finish',x['hc_finish'],.15,.35),
        ('weight_stream',x['mix13']+x['mix2'],.01,.03),
        ('gdn_scan',x['gdn_scan'],.04,.10),
        ('hc_prefill',x['hc_gate']+x['hc_proj_up'],.10,.25),
        ('prefill_moe',x['humming_w13']+x['humming_w2'],.03,.07)):
        phase='pp' if name in ('gdn_scan','hc_prefill','prefill_moe') else 'dec'
        base_us=float(b['window'])*1000 if phase=='dec' else 4608*1e6/float(b['pp'])
        r=dict(k=k,phase=phase,scenario=name,base_us=base_us,proxy_us=val)
        for tag,pct in (('low',lo),('high',hi)):
            delta=pct*val
            r[tag+'_fraction']=pct
            r[tag+'_saved_us']=delta
            r[tag+'_tps_pct']=100*(base_us/(base_us-delta)-1)
        scenarios.append(r)
save('scenarios',scenarios)
print('Rows by table',len(p),len(ratios),len(scenarios))
