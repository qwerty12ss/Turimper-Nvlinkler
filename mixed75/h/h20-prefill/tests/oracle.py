import os,sys,torch as t
from pathlib import Path
sys.path.insert(0,os.environ['F']+'/src')
dev=int(sys.argv[1]);t.cuda.set_device(dev)
import extras,pp20
from vllm.models.qwen4_exp.nvidia.ops import qsa_sm75_paged as qsa
pp20.ROOT=Path(os.environ['Y']);pp20.track=True
t.manual_seed(1244+dev)
old=qsa.launch_paged_wmma
for ps,rows in [(64,131072),(2304,262144),(2304,524288)]:
    pages=(rows+ps-1)//ps
    q,g=t.randn((4608,8,2,256),dtype=t.float16,device='cuda').unbind(2)
    k,v=t.randint(0,256,(pages,ps,2,1,256),dtype=t.uint8,device='cuda').unbind(2)
    tab=t.randperm(pages,dtype=t.int32,device='cuda')[None,:]
    req=t.zeros(4608,dtype=t.int32,device='cuda')
    ix=t.randint(0,rows//4,(4608,513),dtype=t.int32,device='cuda')
    idx=(ix[:,:,None]*4+t.arange(4,device='cuda',dtype=t.int32)).flatten(1)
    idx[:,-1]=2051
    tmp=t.empty((0,),dtype=t.float32,device='cuda')
    ref=t.empty_like(q);new=t.empty_like(q)
    def args(y):return (q,k,v,idx,tab,req,tmp,tmp,y,g,16.,256.,1,False)
    for edge in [0,1]:
        if edge:
            idx[::3,-1]=32;idx[::5,-1]=0;idx[:,2:-1:7]=-1
            idx[:,4:-1:9]=rows+ps;idx[3,-1]=2054;tab[0,0]=-1;tab[0,1]=pages;req[0]=-1;req[1]=2
        assert old(*args(ref))
        for mode in [4,32]:
            close=extras.attach(dict(pp20=mode),dev)
            assert qsa.launch_paged_wmma(*args(new));close()
            bad=int((ref.view(t.int16)!=new.view(t.int16)).sum())
            print(rows,edge,mode,bad,'bad words',flush=True)
            assert bad==0
