"""Audit alternatives in situ, original outputs always feed the model."""
from pathlib import Path
import json,torch,h11qsa
root=Path(__file__).parent
base=h11qsa.retry
plain=h11qsa.issue
fns={'00':base,**{v:h11qsa.bind(root/('qsa14_'+v+'.so'),'pre11',7,5) for v in ['10','01','11']}}
def begin(cfg,rank):
    global mode,num,records,job,gpu
    job=cfg['name'];gpu=rank;records=[]
    mode=cfg.get('q14','00')
    num=0
    h11qsa.issue=issue if mode!='00' else plain
def issue(f,*a):
    global num
    if f is not base or torch.cuda.is_current_stream_capturing():return plain(f,*a)
    i=num;num+=1
    if mode!='check':return plain(fns[mode],*a)
    if i%19 not in (0,1):return plain(f,*a)
    plain(f,*a)
    output=a[5];ref=output.clone()
    meta=a[6].view(torch.int32).reshape(-1)[:a[7]*4].view(a[7],4)
    cnt=meta[:,:3].clone()
    rec=dict(step=i,n=a[7],width=a[8],rank=gpu)
    # No extra persistent allocation. Same exact scratch, key pages and input.
    for j in range(4):
        v=('00','10','01','11')[(j+(i//19)*2+(i%19))%4]
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        plain(fns[v],*a)
        end.record()
        diff=(ref!=output).count_nonzero().item()
        d2=(meta[:,:3]!=cnt).count_nonzero().item()
        rec[v]=[round(start.elapsed_time(end)*1000,3),diff,d2]
    output.copy_(ref)
    records.append(rec)
def finish(rec):
    h11qsa.issue=plain
    rec['q14']=[mode,num]
    if records:
        with (root/('q14-'+job+'-'+str(gpu)+'.json')).open('w') as f:json.dump(records,f)
        print('H14 QSA',gpu,num,len(records),sum(e[v][1]+e[v][2] for e in records for v in fns),flush=True)
