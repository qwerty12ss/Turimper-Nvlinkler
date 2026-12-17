"""Independent GPU correctness checks for STATIC, including a poisoned next layer."""
from core import *
import ctypes as C
from types import SimpleNamespace
eng=perf/'tp2-H11-tests-engine-1216'
assert (eng/'resident.py').is_file()
pre=json.loads((eng/'profiles/512.json').read_text())['prefill']
split=json.loads((eng/'mix.json').read_text())['ids']
n=4608
@torch.inference_mode()
def run():
    streams=init()
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe,scalar_types
    from humming.ops.gemm import humming_gemm
    from humming import ops as hops
    live=module('static_resident_audit',eng/'resident.py')
    idx=C.CDLL(str(eng/'route75.so'));P=C.c_void_p
    idx.static_index.argtypes=[P,P,C.c_int,P];idx.static_index.restype=C.c_int
    lib=C.CDLL(str(eng/'.build/liboverlap.so'))
    lib.split.argtypes=[P]*5+[C.c_int,P,C.c_int,P];lib.split.restype=C.c_int
    cards=[]
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            order=torch.tensor(pre['order'],device='cuda',dtype=torch.int32)
            inv=order.argsort(1).int().contiguous()
            pool=SimpleNamespace(inv=inv,idx=idx)
            cap=pre['cap']
            exposures=0
            def mapping(l):
                fmt=torch.full((256,),-1,device='cuda',dtype=torch.int32)
                if split[l]:fmt[split[l]]=torch.arange(len(split[l]),device='cuda',dtype=torch.int32)
                filt=torch.arange(256,device='cuda',dtype=torch.int32).masked_fill(fmt>=0,-1)
                return fmt,filt
            def apply(l,ids,filt):
                nonlocal exposures
                a,b,c=moe_align_block_size(ids,64,256,filt,ignore_invalid_experts=True)
                # Same expert_ids allocation for W13/W2. A double permutation would fail.
                kw={'expert_ids':b}
                live.Pool.align(pool,40+l,kw,dict(kw))
                num=int(c.item());assert num%64==0
                picks=a[:num].cpu().numpy();phys=b[:num//64].cpu().numpy()
                assert np.all((phys>=0)&(phys<cap[l]))
                valid=picks<n*8
                pairs=picks[valid]
                route=ids.cpu().numpy().reshape(-1)
                assert np.all((route>=0)&(route<256))
                keep=np.ones_like(route,dtype=bool) if filt is None else filt.cpu().numpy()[route]>=0
                assert np.array_equal(np.bincount(pairs,minlength=n*8),keep)
                assert np.array_equal(np.asarray(pre['order'][l])[np.repeat(phys,64)[valid]],route[pairs])
                exposures+=len(pairs)
                return a,b,c
            raw=(torch.arange(n*8,device='cuda',dtype=torch.int32)%256).view(n,8)
            for l in range(40):
                _,f=mapping(l)
                apply(l,raw,None if l in (0,39) else f)
            assert exposures==7168*(n*8//256)
            assignments_audit=exposures
            # Snapshot of layer 20. Both sides see the same local tensors.
            l=20;fmt,filt=mapping(l)
            src=perf/f'tp2-ncu-5-1214/control/sample-jsonedit-{r}'
            def read(i,*shape):
                a=np.fromfile(src/str(i),dtype='i4' if i%2==0 else 'f2')
                return torch.from_numpy(a.reshape(256,*shape)).cuda()
            assert torch.equal(fmt,read(2))
            raww={'w13':(read(6,128,2048),read(7,16,512)),'w2':(read(8,16,8192),read(9,2,2048))}
            def physical(t):
                z=torch.full_like(t,float('nan') if t.is_floating_point() else 0x7f7f7f7f)
                torch.index_select(t,0,order[l,:cap[l]],out=z[:cap[l]])
                return z
            packed={key:tuple(physical(t) for t in pair) for key,pair in raww.items()}
            meta=json.loads((perf/f'tp2-mixw2-1214/packed30-{r}.json').read_text())['20']
            nv=[]
            for j,(_,size,dtype,shape) in enumerate(meta):
                blob=torch.from_numpy(np.fromfile(src/str(10+j),dtype='u1')).cuda()
                assert blob.numel()==size
                nv.append(blob.view(getattr(torch,dtype)).view(shape))
            cfg=json.loads((perf/'tp2-moe-design-1214/profile3moe512/config0.json').read_text())
            for key in ('w13','w2'):
                t=next(t for lo,hi,t in cfg[key]['tune'] if lo<n*8<=hi)
                if key=='w13':t['use_stream_k']=False
                assert t['block_shape'][0]==64 and not t['use_stream_k']
                cfg[key]['tune']=t
            x=torch.cat(load_x(r)).repeat(n//24,1)
            gate=torch.from_numpy(bf16_to_f16[weight(l,'mlp.gate')]).cuda()
            locks=torch.zeros(65536,dtype=torch.int32,device='cuda')
            both=x.new_empty((n*8,512));down=x.new_empty((n*8,2048));out=x.new_empty((n,2048))
            def calculate(ids,mask,prob,original):
                if original:
                    a,b,c=moe_align_block_size(ids,64,256,None,ignore_invalid_experts=True)
                else:a,b,c=apply(l,ids,mask)
                weights=raww if original else packed
                def gemm(k,u,y,tk):
                    t=cfg[k]
                    humming_gemm(layer_config=t['layer'],compute_config=json.dumps(t['compute']),tuning_config=json.dumps(t['tune']),
                        inputs=u,weight=weights[k][0],weight_scale=weights[k][1],outputs=y,sorted_ids=a,expert_ids=b,num_tokens_padded=c,
                        locks=locks,top_k=tk,valid_shape_m=n*8)
                down.fill_(float('nan'));out.fill_(float('nan'));both.fill_(float('nan'))
                if mask is not None:both.zero_()
                gemm('w13',x,both,8)
                act=hops.process_input(inputs=both,activation_type='binary_split',activation_impl='(a / (1.f + expf(-a))) * b')[0]
                gemm('w2',act,down,1)
                moe_fused_mul_sum(inputs=down.view(n,8,2048),topk_weights=prob,topk_ids=ids,expert_map=mask,outputs=out)
                return out.clone()
            fp4=torch.tensor(split[l][:8],device='cuda',dtype=torch.int32)
            fp8=order[l,:8]
            for scenario in ('mixed','only_nv4','only_fp8'):
                ids=raw.clone()
                if scenario=='mixed':
                    ids[0]=fp4;ids[1]=fp8;ids[2,:4]=fp8[:4];ids[2,4:]=fp4[:4]
                else:ids.copy_(fp4 if scenario=='only_nv4' else fp8)
                prob=torch.softmax((x@gate.T).float().gather(1,ids.long()),dim=1)
                prob[1,0]=0 # A genuine zero-probability FP8 expert must still be legal.
                aa,bb,cc,dd,ee,ff=nv
                part=fused_marlin_moe(x,aa,dd,None,None,bb,ee,prob,ids,scalar_types.float4_e2m1f.id,
                    global_num_experts=256,expert_map=fmt,global_scale1=cc,global_scale2=ff,stable_rows=True)
                # Isolate all-padding edge in the FP8 branch and retain the other rows.
                if scenario=='mixed':ids[-1]=-1;part[-1].zero_()
                orig=torch.empty_like(ids);pw=torch.empty_like(prob)
                stats=torch.zeros(3,device='cuda',dtype=torch.int32)
                rc=lib.split(ids.data_ptr(),prob.data_ptr(),fmt.data_ptr(),orig.data_ptr(),pw.data_ptr(),ids.numel(),
                             stats.data_ptr(),pre['order'][l][0],s.cuda_stream)
                assert rc==0
                filtered=torch.where(ids>=0,ids,split[l][0])
                ref=calculate(orig,None,pw,True)
                baseline=calculate(orig,None,pw,False)
                after=calculate(filtered,filt,pw,False)
                if scenario=='mixed':assert not bool(after[0].count_nonzero()) and not bool(after[-1].count_nonzero())
                if scenario=='only_nv4':assert not bool(after.count_nonzero())
                if scenario=='only_fp8':assert not bool(part.count_nonzero())
                assert bool(torch.isfinite(part).all())
                d0=diff(ref,baseline);d1=diff(ref,after);d2=diff(ref+part,after+part)
                row=dict(gpu=r+3,scenario=scenario,active_pairs_checked=assignments_audit,logical=10240,cap=cap[l],
                        baseline_err=d0,filtered_err=d1,mixed_err=d2)
                cards.append(row);print(row,flush=True)
                assert d0+d1+d2==0
    csvout(home/'results10'/'static-alias.csv',cards)
if __name__=='__main__':run()
