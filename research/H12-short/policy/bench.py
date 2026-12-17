"""Run with lab.sh gate.py /absolute/path/bench.py. Never starts an engine."""
from pathlib import Path
import os,subprocess,csv,sys,hashlib,time,statistics as st,ctypes as C
assert Path.cwd().name.startswith(('tp2-H11-','tp2-H12-'))
uuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(uuids)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==uuids
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['t']='/dev/shm/h11-k7.2RM4U9'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
import torch
import numpy as np
from screen import ROOT,PERF,Task,fit,save
from freeze import vector,labels
torch.set_num_threads(1)
assert torch.cuda.device_count()==2 and all('2080 Ti' in torch.cuda.get_device_name(i) for i in [0,1])
torch.set_grad_enabled(False)
P=C.c_void_p
def library(path,has12):
    lib=C.CDLL(str(path))
    lib.config10.argtypes=[C.c_int,C.c_int,P]
    if has12:lib.config12.argtypes=[C.c_int]
    lib.reset_policy.argtypes=[P]
    lib.propose_tree.argtypes=[P]*6
    lib.walk_tree.argtypes=[P]*8
    return lib
ref=PERF/'tp2-H10-lab-1215/draft/tree7.so'
assert hashlib.sha256(ref.read_bytes()).hexdigest()=='60367c246c1b851169633609cb95c4bd7fb21f1b057ee869b267b7992335c228'
base=library(ref,False)
candidate=library(ROOT/'tree12.so',True)
methods={-1:'D3',0:'D3',1:'D3',2:'W5',3:'W7EI',4:'W7',5:'I',6:'E',7:'W7I',8:'W7EI',9:'W7'}
def configure(arm,stream):
    lib=candidate if arm>=0 else base
    assert lib.config10(3,0,fit.ctypes.data)==0
    if arm>=0:assert lib.config12(arm)==0
    assert lib.reset_policy(stream)==0
    return lib
tasks=[Task(name) for name in ['seo','scene','jsonedit','guide']]
golden={(d.name,k):d.predict(vector(*vs))[0] for d in tasks for k,vs in labels.items()}
def validation(task,device,variant):
    d=task; n=d.n
    stream=torch.cuda.current_stream(device).cuda_stream
    lib=configure(variant,stream)
    raw=torch.tensor(d.raw.astype(np.int32),device=device)
    output=raw[:,2016:2144].contiguous()
    packed=torch.empty((n,7),dtype=torch.int32,device=device)
    stats=torch.zeros(20,dtype=torch.int32,device=device)
    payload=torch.empty((n,17),dtype=torch.int32,device=device)
    t0=output.data_ptr(); d0=packed.data_ptr(); r0=raw.data_ptr(); p0=payload.data_ptr(); a=stats.data_ptr()
    call=lib.propose_tree;walk=lib.walk_tree
    for j in range(n):
        r=r0+j*2169*4;p=p0+j*17*4
        if call(t0+j*512,r,r+112*4,r+1904*4,d0+j*28,stream): raise RuntimeError('build')
        if walk(r+2016*4,r+2144*4,r+2152*4,p,p+32,p+64,a,stream): raise RuntimeError('history')
    teacher=payload.cpu().numpy()
    assert np.array_equal(teacher[:,16],d.count)
    mat=output.cpu().numpy().reshape(n,8,16)
    packed_cpu=packed.cpu().numpy()
    assert np.array_equal(mat[:,1:,10],packed_cpu)
    actual=d.raw[:,2016:2144].reshape(n,8,16)
    diff=np.count_nonzero((actual[:,:,8:14]!=mat[:,:,8:14]).any((1,2)))
    root=mat[:,0]
    assert (root[:,8]==-1).all() and (root[:,9]==0).all() and (root[:,0]==0).all()
    # Check every live path, direct parent, sibling uniqueness and degree.
    ar=np.arange(n)
    widths=np.zeros((n,8),np.int32)
    for k in range(1,8):
        y=mat[:,k];p=y[:,8];depth=y[:,9]
        assert ((p>=0)&(p<k)).all()
        parent=mat[ar,p]
        assert np.array_equal(depth,parent[:,9]+1)
        assert np.all(y[ar,depth]==k)
        assert np.all((y[:,:8]==parent[:,:8])|(np.arange(8)>=depth[:,None]))
        assert (widths[ar,p]==y[:,13]).all()
        for h in range(1,k):
            assert not ((mat[:,h,8]==p)&(mat[:,h,10]==y[:,10])).any()
        widths[ar,p]+=1
    assert np.array_equal(widths,mat[:,:,12])
    assert (widths.sum(1)==7).all()
    # Drive the unchanged GPU verifier with the true continuation at each node
    # depth. These target arrays are synthetic for counterfactual branches.
    target=np.pad(d.gz,((0,0),(0,1)),constant_values=0)[ar[:,None],mat[:,:,9]].copy()
    target[target<0]=0
    y=torch.tensor(target,device=device)
    tokens=raw[:,2152:2160].contiguous();tokens[:,1:]=packed
    assert lib.reset_policy(stream)==0
    stats.zero_()
    for j in range(n):
        p=p0+j*17*4
        if walk(t0+j*512,y.data_ptr()+32*j,tokens.data_ptr()+32*j,p,p+32,p+64,a,stream):raise RuntimeError('verify')
    actual_out=payload.cpu().numpy()
    valid=d.valid
    score=golden[d.name,methods[variant]]
    wrong=int(np.count_nonzero(actual_out[valid,16]-1!=score[valid]))
    supported=(np.arange(7)<np.minimum(actual_out[:,16],7)[:,None])&valid[:,None]
    assert np.array_equal(actual_out[:,8:15][supported],d.gz[supported])
    assert stats[0].item()==0 and stats[1].item()==n and stats[7:12].sum().item()==n and stats[12:].sum().item()==n
    return dict(gpu=device.index+3,task=task.name,arm=variant,policy=methods[variant],windows=n,valid=int(valid.sum()),
                changed_trees=int(diff),max_width=int(widths.max()),wide_windows=int((widths.max(1)>4).sum()),mismatch=wrong,
                accepted=int(actual_out[valid,16].sum()-valid.sum()),tree_hash=hashlib.sha256(mat.tobytes()).hexdigest()[:16])
def stress(device):
    # Force maximal fan-out at root, check direct acceptance of child 7.
    s=torch.cuda.current_stream(device).cuda_stream
    lib=configure(3,s)
    ids=torch.arange(112,device=device,dtype=torch.int32)+100
    x=torch.zeros(1792,device=device,dtype=torch.float32)
    t=torch.zeros((8,16),device=device,dtype=torch.int32)
    temp=torch.empty(8,device=device,dtype=torch.int32); temp.zero_()
    stats=torch.zeros(20,device=device,dtype=torch.int32)
    assert lib.propose_tree(t.data_ptr(),ids.data_ptr(),x.data_ptr(),x.data_ptr(),temp[1:].data_ptr(),s)==0
    assert t[0,12].item()==7 and t[7,13].item()==6 and temp[7].item()==106
    tar=temp.clone();tar[0]=106;tar[7]=180
    r=torch.empty(17,device=device,dtype=torch.int32)
    assert lib.walk_tree(t.data_ptr(),tar.data_ptr(),temp.data_ptr(),r.data_ptr(),r[8:].data_ptr(),r[16:].data_ptr(),stats.data_ptr(),s)==0
    assert r[:2].tolist()==[0,7] and r[8:10].tolist()==[106,180] and r[16].item()==2
    assert stats[11].item()==1 and stats[13].item()==1 and stats[12:].sum().item()==1
def timings(device):
    batch=128
    src=np.vstack([s.raw[np.linspace(0,s.n-1,batch//4).astype(int)] for s in tasks])
    buf=torch.tensor(src.copy(),device=device); tree=buf[:,2016:2144].contiguous()
    saved=tree.clone()
    out=torch.empty((batch,7),dtype=torch.int32,device=device)
    aux=torch.zeros(40,dtype=torch.int32,device=device)
    stream=torch.cuda.current_stream(device);s=stream.cuda_stream
    graphs=[];r0=buf.data_ptr();d0=out.data_ptr();t0=tree.data_ptr()
    for arm in (-1,0):
        lib=configure(arm,s)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            for j in range(batch):
                r=r0+j*2169*4
                if lib.propose_tree(t0+j*512,r,r+112*4,r+1904*4,d0+j*28,s):raise RuntimeError('capture')
        graphs.append(g)
    results=[];samples=[];digests={}
    for arm in (-1,0,1,2,3,4,5,6,7,8,9):
        lib=configure(arm,s)
        # Expose realistic history by replaying the first part of the guide.
        for j in range(batch):
            r=r0+j*2169*4;a=aux.data_ptr()
            assert not lib.walk_tree(r+2016*4,r+2144*4,r+2152*4,a,a+32,a+64,a+68,s)
        tree.copy_(saved)
        g=graphs[int(arm>=0)]
        g.replay()
        digests[arm]=hashlib.sha256(tree.cpu().numpy().tobytes()).hexdigest()
    for arm in (0,1):assert digests[arm]==digests[-1],('graph mismatch',arm)
    assert digests[3]==digests[8] and digests[4]==digests[9]
    for j in range(13):
        for arm in ((-1,0,1,3,8) if j%2==0 else (8,3,1,0,-1)):
            lib=configure(arm,s)
            for i in range(batch):
                r=r0+i*2169*4;a=aux.data_ptr()
                assert not lib.walk_tree(r+2016*4,r+2144*4,r+2152*4,a,a+32,a+64,a+68,s)
            g=graphs[int(arm>=0)]
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            g.replay();start.record()
            for _ in range(2):g.replay()
            end.record();end.synchronize()
            val=start.elapsed_time(end)*1000/(2*batch)
            samples.append(dict(gpu=device.index+3,arm=arm,pair=j,us=val))
    old=[i['us'] for i in samples if i['arm']==-1]
    for arm in (-1,0,1,3,8):
        us=[i['us'] for i in samples if i['arm']==arm]
        diff=[x-y for x,y in zip(old,us)]
        results.append(dict(gpu=device.index+3,arm=arm,us=round(st.median(us),6),saved_us=round(st.median(diff),6),wins=sum(x>0 for x in diff),pairs=len(diff)))
    return samples,results
rows=[];times=[];summ=[]
for rank in range(2):
    device=torch.device('cuda',rank)
    with torch.cuda.device(device):
        s=torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            for trial in (-1,0,1,3,8,4,9,2,5,6,7):
                group=[validation(x,device,trial) for x in tasks]
                rows+=group;save('validation.csv',rows)
                print('valid',rank,trial,'changed',sum(x['changed_trees'] for x in group),'mismatch',sum(x['mismatch'] for x in group),flush=True)
            stress(device)
            ts,ss=timings(device)
            times+=ts;summ+=ss;save('timings.csv',times);save('times.csv',summ)
            for line in ss:print('time',line,flush=True)
    s.synchronize()
assert not sum(x['mismatch'] for x in rows)
for name in [x.name for x in tasks]:
    for armset in [(-1,0,1),(3,8),(4,9),(2,),(5,),(6,),(7,)]:
        assert len(set(x['tree_hash'] for x in rows if x['task']==name and x['arm'] in armset))==1,(armset,name)
print('POLICY12 PASS',flush=True)
