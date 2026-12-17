"""FP32 GDN recurrence with all states, checkpoints, ragged phase and graph timing."""
from core import *
@torch.inference_mode()
def run():
    streams=init()
    models={'H10':module('pipeline9',base/'pipeline9.so')}
    shift=module('pipeline12b',home/'pipeline12b.so')
    duo=module('pipeline12c',home/'pipeline12c.so')
    for count in (2,4,8):
        if count!=2:models['stock'+str(count)]=models['H10']
        models['shift'+str(count)]=shift
        models['duo'+str(count)]=duo
    for dims in ((1,2,3,4,5,7,8,11,127,128,129,255,256,257),(1024,),(4608,)):
        gs={};tests={};keep=[];n=sum(dims)
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                # Real input projection and hidden vectors. No convolution, controlled gates/state.
                x=torch.cat(load_x(r),dim=0).repeat((n+23)//24,1)[:n]
                w,wa=projection(layers[0],r)
                u=x@w.T;ba=(x@wa.T).float()
                q,k,v,_=torch.split(u,(1024,1024,2048,2048),dim=-1)
                q,k=[torch.nn.functional.normalize(t.reshape(1,n,8,128).float(),dim=-1).half() for t in (q,k)]
                v=torch.nn.functional.silu(v.reshape(1,n,16,128).contiguous())
                a,b=torch.chunk(ba,2,dim=-1)
                gate=-torch.nn.functional.softplus(b.view(1,n,16)).contiguous()
                beta=torch.sigmoid(a.view(1,n,16)).contiguous()
                state=torch.randn((len(dims),16,128,128),device='cuda',dtype=torch.float32)*.05
                pos=torch.tensor([0,*np.cumsum(dims)],device='cuda',dtype=torch.int32)
                starts=torch.tensor([0,*np.cumsum([t//128 for t in dims])],device='cuda',dtype=torch.int64)
                keep.extend((q,k,v,gate,beta,pos,starts,state))
                def calc_ck(m):
                    ck=state.new_full((sum(t//128 for t in dims),16,128,128),float('nan'))
                    output,final=m.gdn_forward_varlen_checkpoints(q,k,v,gate,beta,state.clone(),128**-.5,pos,ck,starts,128)
                    return output,final,ck
                def calc(m):
                    if len(dims)==1:return m.gdn_forward(q,k,v,gate,beta,state.clone(),128**-.5)
                    return m.gdn_forward_varlen(q,k,v,gate,beta,state.clone(),128**-.5,pos)
                os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='2'
                ref=calc(models['H10']);ckref=calc_ck(models['H10'])
                keep.extend((ref,ckref))
                for name,m in models.items():
                    os.environ['VLLM_QWEN4_SM75_GDN_WARPS']=name[-1] if name!='H10' else '2'
                    result=calc(m);ckout=calc_ck(m);out=[None]
                    def cb():out[0]=calc(m)
                    g=capture(s,cb,1)
                    keep.append(out[0])
                    errs=[diff(ref[i],result[i])+diff(ref[i],out[0][i])+diff(ckref[i],ckout[i]) for i in range(2)]+[diff(ckref[2],ckout[2])]
                    tests[r,name]=dict(bitdiff=sum(errs),output_err=errs[0],state_err=errs[1],checkpoint_err=errs[2],
                                       lengths=len(dims),tokens=n,checkpoint_count=ckref[2].shape[0],timed='dense' if len(dims)==1 else 'ragged')
                    gs[r,name]=g
        measure('12c','scan_'+str(n),gs,streams,tests,unit=1,replays=3)
if __name__=='__main__':run()
