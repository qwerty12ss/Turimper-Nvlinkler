"""Real gate projections and adversarial ties vs H10's own stable extension."""
from core import *
import top7
def native():
    for pattern in ('_C_stable_libtorch*.so','_moe_C_stable_libtorch*.so'):
        (path,)=(base/'.build/site/vllm').glob(pattern)
        torch.ops.load_library(str(path))
    return torch.ops._moe_C.topk_softmax
def newout():
    return [torch.empty((8,8),device='cuda',dtype=t) for t in (torch.float32,torch.int32,torch.int32)]
@torch.inference_mode()
def run():
    streams=init();op=native()
    gs={};tests={};keep=[]
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            xs=load_x(r)
            actual=[]
            for l in range(40):
                w=torch.from_numpy(bf16_to_f16[weight(l,'mlp.gate')]).contiguous().cuda()
                assert w.shape==(256,2048)
                actual.extend([torch.nn.functional.linear(x,w) for x in xs])
            assert len(actual)==120 and torch.isfinite(torch.stack(actual)).all()
            corner=[torch.zeros_like(actual[0]),torch.arange(2048,device='cuda').view(8,256).half(),
                    torch.randint(-4,5,(8,256),device='cuda').half(),torch.full_like(actual[0],float('-inf'))]
            special=torch.randn_like(actual[0]);special[3,77]=float('inf');special[5,0]=float('nan')
            corner.append(special)
            for tid in (0,1,7,8,126,127,128,255):
                z=torch.zeros_like(actual[0]);z[:,tid]=.125;z[:,255-tid]=.125;corner.append(z)
            cases=[(x,True,None) for x in actual+corner]
            cases.extend([(x,False,None) for x in actual[::6]+corner])
            mask=torch.tensor([0,0,1,0,1,0,1,1],device='cuda',dtype=torch.bool)
            cases.extend((x,True,mask) for x in actual[::10])
            ref=[]
            for x,ren,pad in cases:
                o=newout();op(*o,x,ren,None,pad);ref.append(o)
            ref=[torch.stack([z[j] for z in ref]) for j in range(3)]
            keep.extend((cases,actual,ref))
            for key in ['H10']+[f'{k}_{v}' for k in ('exact','fast') for v in range(8)]:
                if key!='H10':k,v=key.split('_');dll=top7.load(k);v=int(v)
                out=[torch.empty_like(a) for a in ref]
                def do(i,x,n,pad):
                    p,ids,src=(y[i] for y in out)
                    if key=='H10':op(p,ids,src,x,n,None,pad)
                    else:top7.launch(dll,v,x,p,ids,src,n,pad)
                for i,(x,n,pad) in enumerate(cases):do(i,x,n,pad)
                errs=[diff(i,j) for i,j in zip(ref,out)]
                real=[diff(i[:120],j[:120]) for i,j in zip(ref,out)]
                if not sum(errs):
                    def run40():
                        for j in range(40):do(3*j,actual[3*j],True,None)
                    g=capture(s,run40,1)
                    gs[r,key]=g;keep.append(out)
                    for n in range(3):errs[n]+=diff(ref[n][:120:3],out[n][:120:3])
                tests[r,key]=dict(bitdiff=sum(errs),real_diff=sum(real),prob_diff=errs[0],ids_diff=errs[1],idx_diff=errs[2],rows=len(cases)*8)
            assert tests[r,'H10']['bitdiff']==0
    measure(7,'top8',gs,streams,tests,unit=40,replays=15)
if __name__=='__main__':run()
