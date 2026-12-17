"""Remove only FP8 zero-weight dummy rows, at H10's real 4608-row prefill tile."""
from core import *
@torch.inference_mode()
def run():
    streams=init()
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
    from humming.ops.gemm import humming_gemm
    from humming import ops as hops
    gs={};tests={};keep=[];n=4608
    cfg=json.loads((perf/'tp2-moe-design-1214/profile3moe512/config0.json').read_text())
    for _,_,t in cfg['w13']['tune']:t['use_stream_k']=False
    for key in ('w13','w2'):
        t=next(t for lo,hi,t in cfg[key]['tune'] if lo<n*8<=hi)
        assert t['block_shape'][0]==64 and not t['use_stream_k']
        cfg[key]['tune']=t  # compile only the actual 36864 profile
    # Use an archived prefill histogram rather than decoder IDs. Decode
    # windows can have a dramatically different NVFP4 frequency on this layer.
    folder=perf/'weicj-fp8-repeat-tp2-20261211/B256_guide_1'
    counts=np.load(folder/'counts0.npz')['counts'].astype(np.int32)
    assert np.array_equal(counts,np.load(folder/'counts1.npz')['counts'])
    assert counts.shape==(64,40,256) and (counts.sum(-1)==4096*8).all()
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            src=perf/f'tp2-ncu-5-1214/control/sample-jsonedit-{r}'
            def read(i,*shape):
                a=np.fromfile(src/str(i),dtype='i4' if i%2==0 else 'f2')
                return torch.from_numpy(a.reshape(256,*shape)).cuda()
            w={'w13':(read(6,128,2048),read(7,16,512)),'w2':(read(8,16,8192),read(9,2,2048))}
            em=read(2);fmt=em.cpu().numpy()>=0
            inds=[l for l,L in enumerate(json.loads((base/'mix.json').read_text())['ids']) if sorted(L)==np.flatnonzero(fmt).tolist()]
            assert len(inds)==1
            layer=inds[0]
            x=torch.cat(load_x(r)).repeat(n//24,1)
            hits=counts[:,layer,fmt].sum(-1)
            chunk=int(np.argmin(abs(hits-np.median(hits))))
            target=counts[chunk,layer].astype(np.float64)*(n/4096)
            freq=target.astype(np.int32)
            extra=int(n*8-freq.sum())
            freq[np.argsort(freq-target,kind='stable')[:extra]]+=1
            assert freq.max()<=n and freq.sum()==n*8
            rng=np.random.default_rng(7460)
            shuffle=rng.permutation(256)
            assignments=np.repeat(shuffle,freq[shuffle]).reshape(8,n).T
            assignments=rng.permuted(assignments[rng.permutation(n)],axis=1)
            assert np.all(np.diff(np.sort(assignments,axis=1),axis=1)>0)
            ids=torch.from_numpy(np.ascontiguousarray(assignments,dtype='i4')).cuda()
            assert bool(((ids>=0)&(ids<256)).all())
            skip=em[ids.long()]>=0
            f=torch.arange(256,device='cuda',dtype=torch.int32).masked_fill(em>=0,-1)
            backup=int(np.flatnonzero((~fmt)&(freq>0))[0])
            route=ids.masked_fill(skip,backup)
            gate=torch.from_numpy(bf16_to_f16[weight(layer,'mlp.gate')]).cuda()
            prob=torch.softmax((x@gate.T).float().gather(1,ids.long()),dim=1).masked_fill(skip,0)
            locks=torch.zeros(65536,dtype=torch.int32,device='cuda')
            both=x.new_empty((n*8,512));down=x.new_full((n*8,2048),float('nan'));out=x.new_empty((n,2048))
            keep.extend((x,w,ids,f,route,prob,locks,both,down,out))
            for name in ('H10','skip'):
                mask,top=(None,route) if name=='H10' else (f,ids)
                def perform():
                    a,b,c=moe_align_block_size(top,64,256,mask,ignore_invalid_experts=True)
                    def gemm(k,u,y,tk):
                        t=cfg[k]
                        humming_gemm(layer_config=t['layer'],compute_config=json.dumps(t['compute']),tuning_config=json.dumps(t['tune']),
                            inputs=u,weight=w[k][0],weight_scale=w[k][1],outputs=y,sorted_ids=a,expert_ids=b,num_tokens_padded=c,
                            locks=locks,top_k=tk,valid_shape_m=n*8)
                    if mask is not None:both.zero_()
                    gemm('w13',x,both,8)
                    act=hops.process_input(inputs=both,activation_type='binary_split',activation_impl='(a / (1.f + expf(-a))) * b')[0]
                    gemm('w2',act,down,1)
                    moe_fused_mul_sum(inputs=down.view(n,8,2048),topk_weights=prob,topk_ids=top,expert_map=mask,outputs=out)
                    return c
                down.fill_(float('nan'))
                padded=int(perform().item())
                if name=='H10':ref=out.clone();dref=down.clone();bref=both.clone()
                err=diff(ref,out)
                active=~skip.flatten()
                be=diff(bref[active],both[active]);de=diff(dref[active],down[active])
                expected=np.bincount(top.cpu().numpy().reshape(-1),minlength=256)
                if mask is not None:expected[fmt]=0
                assert padded==int(((expected+63)//64).sum()*64)
                g=capture(s,perform,1)
                err+=diff(ref,out)
                tests[r,name]=dict(bitdiff=err+be+de,output_err=err,gate_err=be,down_err=de,
                    padded=padded,dummy=int(skip.sum()),layer=layer,tokens=n,archive_chunk=chunk,archive_dummy=int(hits[chunk]))
                gs[r,name]=g
            assert tests[r,'H10']['bitdiff']==0
    measure(10,'fp8tile',gs,streams,tests,unit=1,replays=2)
if __name__=='__main__':run()
