"""Time R6 vs five W13 and W2 schedules for archived and synthetic resident routes, on both TP shards."""
import sys,ctypes as ct,random,json,statistics
from pathlib import Path
from generate import BASE,HERE
from routes import tags, sample, routes
import numpy as np
import torch

INNER=8
def bind(so):
    lib=ct.CDLL(str(so))
    for f in (lib.paired13,lib.paired2):
        f.argtypes=[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*9+[ct.c_int,ct.c_void_p]
        f.restype=ct.c_int
    return lib
def check(rc):
    if rc!=0:raise RuntimeError(('CUDA',rc))

class Trial:
    def __init__(self,k,rank,stream,libs):
        self.rank,self.s=rank,stream
        d=sample(k,rank)
        self.data=[torch.from_numpy(np.fromfile(d/str(i),dtype='u1')).cuda() for i in range(16)]
        self.ptr=[t.data_ptr() for t in self.data]
        self.plan=[torch.empty(shape,dtype=torch.int32,device='cuda') for shape in ((64,4),6,64)]
        self.common=(*(t.data_ptr() for t in self.plan),0)
        self.libs=libs
        self.out={v:{tag:torch.empty(shape,dtype=torch.half,device='cuda')
                 for tag,shape in (('raw',(64,512)),('act',(64,256)),('w2',(64,2048)),('sum',(8,2048)))}
                 for v in libs}
        self.events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.graphs={}
        _,self.first=next(routes(k,rank))
        self.load(self.first)
        for v in self.libs:
            self.apply(v,True,True)
            for op in ('w13','w2','pair'):self.apply(v,op=='pair')
        self.s.synchronize()
        for v in self.libs:
            for op in ('w13','w2','pair'):
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=self.s):
                    for _ in range(INNER):self.apply(v,op=='pair',only2=op=='w2')
                self.graphs[v,op]=g
                g.replay()
                self.s.synchronize()
        for e in self.events:e.record()
        self.s.synchronize()
    def load(self,plan):
        for dst,src in zip(self.plan,plan):dst.copy_(torch.from_numpy(src))
    def apply(self,v,both,audit=False,only2=False):
        lib=self.libs[v]
        p=self.ptr
        y=self.out[v]
        st=self.s.cuda_stream
        if not only2:check(lib.paired13(*self.common,p[4],p[6],p[7],p[10],p[11],p[12],y['act'].data_ptr(),
                           y['raw'].data_ptr() if audit else None,None,110001,st))
        if both or only2:
            check(lib.paired2(*self.common,y['act'].data_ptr(),p[8],p[9],p[13],p[14],p[15],p[1],
                              y['sum'].data_ptr(),y['w2'].data_ptr() if audit else None,111182,st))
    def verify(self,info,plan):
        self.load(plan)
        for trace in (True,False):
            keys=('raw','act','w2','sum') if trace else ('act','sum')
            for v in self.libs:
                for key in keys:self.out[v][key].fill_(float('nan'))
                if trace:self.apply(v,True,True)
                else:self.graphs[v,'pair'].replay()
            for key in keys:
                a=self.out['R6'][key]
                if not bool(torch.isfinite(a).all()):raise RuntimeError(('nonfinite R6',info,self.rank,key,trace))
                for v in self.libs:
                    b=self.out[v][key]
                    diff=int((a.view(torch.int16)!=b.view(torch.int16)).sum())
                    if diff:raise RuntimeError(('bitdiff',info,self.rank,key,trace,diff,v))
        for g in self.graphs.values():g.replay()
        self.s.synchronize()
    def begin(self,v,op):
        with torch.cuda.device(self.rank),torch.cuda.stream(self.s):
            self.events[0].record()
            self.graphs[v,op].replay()
            self.events[1].record()
    def end(self):
        self.events[1].synchronize()
        return 1000*self.events[0].elapsed_time(self.events[1])/INNER

def run(k,streams,libs,rounds,path):
    trials=[]
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):trials.append(Trial(k,r,s,libs))
    records=[[],[]]
    rng=random.Random(137+k)
    for it,((a,pa),(b,pb)) in enumerate(zip(routes(k,0),routes(k,1))):
        assert a==b
        for r,(trial,plan) in enumerate(zip(trials,(pa,pb))):
            with torch.cuda.device(r),torch.cuda.stream(trial.s):trial.verify(a,plan)
        for op in ('w13','w2','pair'):
            times=[{v:[] for v in libs} for r in range(2)]
            order=list(libs)
            rng.shuffle(order)
            for rep in range(rounds):
                if rep%2==0:rng.shuffle(order)
                else:order.reverse()
                for var in order:
                    for trial in trials:trial.begin(var,op)
                    for trial,t in zip(trials,times):t[var].append(trial.end())
            for r,t in enumerate(times):
                records[r].append(dict(**a,op=op,t={v:dict(p50_us=statistics.median(arr),runs_us=arr)
                                                     for v,arr in t.items()}))
            if it==0:print('W13',a,op,[{v:round(statistics.median(arr),2) for v,arr in t.items()} for t in times],flush=True)
        if it%10==0 or it==49:
            for r in range(2):
                target=path/f'w13-{k}-{r}.json'
                tmp=target.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(records=records[r],rounds=rounds,bitwise=True,inner=INNER))+'\n')
                tmp.replace(target)
    assert all(len(rr)==150 for rr in records)
    print('W13 bitwise OK',k,'real + u=16..64, both ranks, eager raw/act/w2/sum and graph act/sum',flush=True)
def main(path,rounds):
    assert torch.cuda.device_count()==2
    torch.set_num_threads(1)
    streams=[]
    for r in range(2):
        assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in torch.cuda.get_device_name(r)
        streams.append(torch.cuda.Stream(device=r))
    libs={'R6':bind(BASE/'h12_pairmix.so'),**{v:bind(HERE/(v+'.so')) for v in ['fix32','pair16','w2addr','fix32+w2addr','pair16+w2addr']}}
    for k in tags:run(k,streams,libs,rounds,path)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
