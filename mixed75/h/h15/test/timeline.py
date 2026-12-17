"""Reconstruct local CUPTI kernel occupancy in time and build-to-build K7 intervals."""
import csv, json, re, sys
from pathlib import Path
import numpy as np
root, out = map(Path,sys.argv[1:])
traces=Path((root/'trace-path').read_text().strip())
windows=[]; summary=[]; kernels=[]; link=[]
def save(filename,table):
    with (out/filename).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
def profile(tag,rank,row):
    prefix=tag+f'-tp{rank}'
    f,=traces.glob(prefix+'-*.tsv')
    pre,u,post,v=map(int,(traces/(prefix+'.clk')).read_text().split())
    lines=f.read_text().splitlines()
    info=lines[0]
    for key in ('dropped','invalid','boundary_excluded','alloc_fail_process'):
        assert re.search(r'\b'+key+r'=0\b',info),info
    start,stop=map(int,re.findall(r'=(\d{17,})',info))
    table={int(a['id']):a for a in csv.DictReader(lines[1:],delimiter='\t')}
    ev=np.loadtxt(f.with_suffix('.events'),dtype='i8')
    ev=ev[np.argsort(ev[:,1],kind='stable')]
    assert sum(int(x['calls']) for x in table.values())==len(ev)
    worker=row['gpu'+str(rank)]
    ms=worker['ms']
    offset=worker['worker_epoch_ns']-start
    slack=worker['unpack_sync_epoch_ns']-worker['worker_epoch_ns']-round(ms['unpack']*1e6)
    origin=offset+max(0,slack)//2
    def select(pattern):
        return ev[np.isin(ev[:,0],[i for i,a in table.items() if pattern in a['kernel']])]
    def clip(a,b,label):
        assert a<b
        q=ev[(ev[:,1]<b)&(ev[:,2]>a)]
        l,r=np.maximum(q[:,1],a),np.minimum(q[:,2],b)
        full=int((r-l).sum())
        if len(r):
            occupied=int(np.maximum(0,r-np.maximum(l,np.r_[a,np.maximum.accumulate(r)[:-1]])).sum())
        else:occupied=0
        summary.append(dict(tag=tag,rank=rank,phase=label,ms=round((b-a)*1e-6,5),calls=len(q),
                            summed_kernel_ms=round(full*1e-6,5),union_ms=round(occupied*1e-6,5),
                            overlap_ms=round((full-occupied)*1e-6,5),
                            no_kernel_ms=round((b-a-occupied)*1e-6,5),
                            error_bound_us=round(slack/2e3,3) if slack>=0 else ''))
        total=np.bincount(q[:,0],weights=(r-l))
        calls=np.bincount(q[:,0])
        for i in np.argsort(-total)[:24]:
            if not total[i]:break
            x=table[i]
            kernels.append(dict(tag=tag,rank=rank,phase=label,kernel_id=i,calls=calls[i],
                                summed_kernel_ms=round(total[i]*1e-6,6),grid='x'.join(x['grid_'+c] for c in 'xyz'),
                                threads='x'.join(x['block_'+c] for c in 'xyz'),symbol=x['kernel'][:164]))
    bounds=['begin','prepared','last_chunk','handoff','first_id','end']
    for a,b in zip(bounds,bounds[1:]):
        clip(max(0,origin+round(ms[a]*1e6)),min(stop-start,origin+round(ms[b]*1e6)),a+'-'+b)
    build=select('sm75tree5build')[:,2]
    n=len(build)-1
    assert n==int(row['recorded_windows'])
    def within(pattern,col):
        q=select(pattern)[:,col]
        q=q[(q>build[0])&(q<build[-1])]
        assert len(q)==n,(pattern,len(q),n)
        return q
    limits=[build[:-1],within('_lookup_ple_embedding_from_pinned_kernel',1),
            within('sm75tree6verify',1),within('finishDelta',2),within('_prepare_dflash_inputs_kernel',1),build[1:]]
    segments=np.diff(np.asarray(limits),axis=0)
    assert segments.min()>=0 and np.array_equal(segments.sum(0),np.diff(build))
    def duration(symbol,count):
        q=select(symbol)
        q=q[(q[:,1]>build[0])&(q[:,2]<build[-1])]
        assert len(q)==n*count,(tag,symbol,len(q),n)
        return (q[:,2]-q[:,1]).reshape(n,count).sum(1)
    groups={'W13':duration('merge13',38),'W2':duration('grouped2',38),
            'keep8':duration('keep8_kernel',38),'score':duration('score11',10),
            'TP':duration('ipc_tp2_remote_push_kernel',92)}
    for i in range(n):
        d=dict(tag=tag,rank=rank,window=i+1,total_us=(build[i+1]-build[i])/1000)
        for k,t in zip(['prepare','target_to_verify','commit','update','draft_to_build'],segments):
            d[k+'_us']=t[i]/1000
        d.update({k+'_sum_us':v[i]/1000 for k,v in groups.items()})
        windows.append(d)
    ipc=select('ipc_tp2_remote_push_kernel')
    t=ipc[(ipc[:,1]>build[0])&(ipc[:,2]<build[-1]),1:]+start-(u+v)//2
    return t.reshape(n,92,2),(pre+post+abs(u-v))/2e3
for folder in sorted((root/'results').glob('links14*')):
    for line in (folder/'results.jsonl').read_text().splitlines():
        r=json.loads(line)
        tag=r['tag']
        print('Profile',tag)
        (a,err),(b,err2)=[profile(tag,i,r) for i in [0,1]]
        left=np.maximum(a[:,:,0],b[:,:,0])
        right=np.minimum(a[:,:,1],b[:,:,1])
        overlap=np.maximum(right-left,0)
        local=np.maximum(a[:,:,1]-a[:,:,0],b[:,:,1]-b[:,:,0])
        link.append(dict(tag=tag,windows=len(a),pushes_per_window=a.shape[1],clock_us=round(err+err2,4),
                    overlap_pct=round(float((overlap>0).mean()*100),4),
                    slower_sum_us=round(local.sum(1).mean()/1000,4),
                    overlap_sum_us=round(overlap.sum(1).mean()/1000,4),
                    difference_us=round((local-overlap).sum(1).mean()/1000,4)))
save('timeline.csv',summary)
save('kernels.csv',kernels)
save('windows.csv',windows)
save('push.csv',link)
