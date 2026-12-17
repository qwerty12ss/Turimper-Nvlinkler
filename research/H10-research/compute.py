"""CPU-only postprocessing of local H9 captures. No CUDA, source edits or model loads."""
import csv
import json
import re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
MOE = BASE/'qwen4-fp8-sm75-tp2'/'mixed75'
H9 = MOE/'h/h9/results'
P = HERE.parent/'qwen4-35b-sm75-tp2-20261204/performance'
T = P/'tp2-H9-profile-1215/traces'
K = (128, 256, 512)
B8 = np.array([512*2048 + 512*16*2, 2048*256 + 2048*2*2])
B4 = np.array([512*1024 + 128*512 + 4, 2048*128 + 16*2048 + 4])
NCU = H9/'profile/ncu.csv'
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def save(name, table):
    with (HERE/f'compute-{name}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=table[0], lineterminator='\n')
        w.writeheader()
        w.writerows(table)

def snapshots():
    data = []
    ncu = rows(NCU)
    for k, label in zip(K, ['jsonedit', 'diffedit', 'last']):
        for rank in [0, 1]:
            src = P/f'tp2-ncu-5-1214/control/sample-{label}-{rank}'
            ids = np.fromfile(src/'0', dtype='<i4')
            fmt = np.fromfile(src/'2', dtype='<i4')
            assert len(ids)==64 and ids.min()>=0 and ids.max()<256 and len(fmt)==256
            uid, n = np.unique(ids, return_counts=True)
            nv = fmt[uid]>=0
            nr = np.count_nonzero(nv)
            alone = n==1
            single4 = (alone & nv).sum()
            single8 = (alone & ~nv).sum()
            for i, op in enumerate(['mix13', 'mix2']):
                [r] = [r for r in ncu if r['gpu']==str(rank+3) and r['k']==str(k) and r['kernel']==op]
                read = int(float(r['read']))
                weights = int(B8[i]*(len(uid)-nr)+B4[i]*nr)
                data.append(dict(k=k, gpu=rank+3, op=op, fp8=len(uid)-nr, nv=nr, single8=single8,
                    single4=single4, total_payload_B=weights, read_B=read,
                    read_diff_pct=round(100*(read/weights-1),5), dram_pct=r['dram'], call_us=float(r['ns'])/1000))
    save('snapshots', data)

def occupancy():
    data = []
    mask = np.zeros((40,256),bool)
    for l, ids in enumerate(json.loads((MOE/'mask30.json').read_text())):
        mask[l,ids] = True
    assert mask.sum()==3072
    for series in ['clock','sm75','uv']:
        for k in K:
            a = np.load(P/f'tp2-{series}-1213/T{k}/routes.npy',mmap_mode='r')
            assert a.shape[1:]==(40,8,8)
            # Histograms over layer x graph x expert. Mask excludes layers 0 and 39.
            g = len(a)
            hist = np.zeros((2,9), np.int64)
            for l in range(1,39):
                c = np.bincount((a[:,l].reshape(g,64)+256*np.arange(g)[:,None]).ravel(),
                                minlength=g*256).reshape(g,256)
                assert c.max()<=8 and (c.sum(axis=1)==64).all()
                for j in [0,1]:
                    hist[j] += np.bincount(c[:,mask[l]==j].ravel(), minlength=9)
            counts = hist[:,1:].sum(axis=1)
            u = counts.sum()/(g*38)
            payload = hist[0]*B8.sum() + hist[1]*B4.sum()
            pct = 100*payload/payload[1:].sum()
            data.append(dict(series=series,k=k,graphs=g,U=round(u,4),
                one_pct=round(100*hist[:,1].sum()/counts.sum(),3),
                one_route_pct=round(100*hist[:,1].sum()/(g*38*64),3),
                one_weight_pct=round(pct[1],3),two_weight_pct=round(pct[2],3),
                fp8_weight_pct=round(100*counts[0]*B8.sum()/payload[1:].sum(),3),
                MiBperRank=round(payload[1:].sum()/g/2**20,3),
                **{f'{fmt}_u{u}':hist[j,u] for j,fmt in enumerate(['fp8','nv']) for u in range(1,9)}))
    save('routes',data)

def measure(k, rank):
    stages = rows(H9/f'profile/kernel_stages{k}.csv')
    selected = [r for r in stages if r['phase']=='dec' and r['gpu']==str(rank+3)]
    def op(r):
        region, name, grid = r['region'],r['name'],r['grid']
        if region=='MoE':
            if name in ('mix13<4>','mix2<2, 1>','join64','sum8'):
                return name.split('<')[0]
            if name.startswith('vllm::act_and_mul_kernel') and grid=='64x1x1':
                return 'silu64'
        if region=='GDN' and name.startswith('cutlass::Kernel2'):
            return {'8x48x1':'qkvz','8x16x1':'out'}.get(grid)
    lookup = {int(r['kernel_id']):op(r) for r in selected if op(r)}
    [file] = T.glob(f'full{k}-tp{rank}-*.tsv')
    with file.open() as f:
        head = f.readline()
        assert 'dropped=0' in head
        offset = int(re.search(r'cupti_start_ns=([0-9]+)',head)[1])
        tick = [int(x['id']) for x in csv.DictReader(f, delimiter='\t') if 'tag_tick' in x['kernel']]
    ids, a, b = np.loadtxt(file.with_suffix('.events'),dtype='i8').T
    boundaries = np.sort(a[np.isin(ids,tick)])
    h = np.load(T/f'full{k}-tp{rank}-host.npy')
    assert len(boundaries)==len(h)+1
    boundaries=boundaries[int(h[:,0].sum()):]
    ng = len(boundaries)-1
    dec=(a>=boundaries[0]) & (a<boundaries[-1])
    cat = np.load(T.parent/f"stage{k}-{rank}.npz")
    stage = cat["cat"][np.searchsorted(cat["time"], a+offset,side="right")-1]
    out=[]
    for op_name in sorted(set(lookup.values())):
        region_id = 3 if op_name in ('out','qkvz') else 6
        ix = np.flatnonzero(dec & (stage==region_id) & np.isin(ids,[id for id,key in lookup.items() if key==op_name]))
        ix = ix[np.argsort(a[ix])]
        count = 30 if op_name in ('qkvz','out') else 38
        assert len(ix)==ng*count, (k,rank,op_name,len(ix),ng)
        assert np.all(np.searchsorted(boundaries,a[ix],side='right')==np.repeat(np.arange(1,ng+1),count))
        dur = (b[ix]-a[ix]).reshape(ng,count)*1e-3
        ms = dur.sum(axis=1)*1e-3
        ref = sum(float(r['ms_per_step']) for r in selected if op(r)==op_name)
        assert abs(ms.mean()-ref)<1.e-6
        out.append(dict(k=k, gpu=rank+3, op=op_name, graphs=ng, calls=len(ix),
            mean_ms=round(ms.mean(),6),p50_ms=round(np.median(ms),6),p95_ms=round(np.percentile(ms,95),6),
            call_mean_us=round(dur.mean(),5),call_p50_us=round(np.median(dur),5),
            call_p95_us=round(np.percentile(dur,95),5),
            layer_min_mean_us=round(dur.mean(axis=0).min(),5), layer_max_mean_us=round(dur.mean(axis=0).max(),5)))
    return out

def sensitivity(metrics):
    data=[]
    for r in rows(H9/'all9.csv'):
        if r['tag']!='coldbest':continue
        k = int(r['k'])
        m = {op:np.mean([t['mean_ms'] for t in metrics if t['k']==k and t['op']==op])
             for op in ('mix13','mix2','qkvz','out')}
        w = float(r['window_ms'])
        v = float(r['decode_tps'])
        moe = m['mix13']+m['mix2']
        gdn = m['qkvz']+m['out']
        # All rows are conditional and assume complete transmission of savings to the critical path.
        for label, benefit in [('MOE-3pct',moe*.03),('MOE-5pct',moe*.05),
            ('GDN-500GBs',gdn-960*2**20/500e6),('GDN-530GBs',gdn-960*2**20/530e6),
            ('GDN-ideal598.4',gdn-960*2**20/598.4e6),('MOE3-GDN500',moe*.03+gdn-960*2**20/500e6)]:
            data.append(dict(k=k,scenario=label,**m,base_ms=round(w,5),base_tps=round(v,3),
                benefit_ms=round(benefit,5),hypothetical_tps=round(v*w/(w-benefit),3)))
    save('sensitivity', data)

if __name__=='__main__':
    snapshots()
    occupancy()
    metrics = [v for k in K for r in (0,1) for v in measure(k,r)]
    save('timing',metrics)
    sensitivity(metrics)
