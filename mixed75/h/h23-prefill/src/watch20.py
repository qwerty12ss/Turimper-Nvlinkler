"""One-request diagnostic, no role in the timed path. Compare logical bytes on CPU."""
from pathlib import Path
import os,json,hashlib,time,traceback
import torch as t
import numpy as np
def attach(cfg,rank):
    import k7_routes
    from vllm.forward_context import get_forward_context
    from vllm.models.qwen4_exp.nvidia import model as M
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    root=Path(cfg['audit'])
    test=int(cfg['watch20'])
    out=(root/f'states{rank}.jsonl').open('w',buffering=1)
    n=int(k7_routes.remaining)
    inp=int(cfg['name'].split('-')[0].split('k')[-1].split('m')[0])*1024
    anchor=root.parent/f'anchor{rank}-{inp}-{n}'
    write=test==1
    if write:anchor.mkdir(exist_ok=True)
    chunk=0; step=0
    def push(**d):
        out.write(json.dumps(dict(chunk=chunk,**d),separators=(',',':'))+'\n')
    def mem():
        return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1048576
    def digest(key,v,direct=True):
        if not isinstance(v,t.Tensor):return
        x=v.detach().contiguous().view(t.uint8).cpu().numpy().reshape(-1)
        sig=hashlib.sha256(memoryview(x)).hexdigest()
        # Replicated inputs and outputs use a shared byte file when identical.
        # Only one writer is needed. Comparison starts after both ranks finish.
        replicated=key.startswith(('output','raw_embed','deep_'))
        file=anchor/f'{chunk}-{key}.dat'
        if replicated:
            shared=root.parent/f'anchor0-{inp}-{n}'
            if write:shared.mkdir(exist_ok=True)
            file=shared/f'{chunk}-{key}-{sig}.dat'
        # On 512K two complete KV + index snapshots per rank cost another
        # 5.625 GiB. Keep a single cold byte file per rank for equal pages.
        page=inp==524288 and key.startswith('end') and ('_kv' in key or '_index' in key)
        if page:
            file=root.parent/f'anchor{rank}-{inp}-{inp}'/f'page-{key}-{sig}.dat'
        count=None
        packed=False
        part=x
        if key=='hidden_states' and x.size and v.ndim==2 and v.size(1)==8192 and v.dtype==t.float16:
            streams=x.reshape(-1,4,4096)
            packed=all(np.array_equal(streams[:,i],streams[:,0]) for i in [1,2,3])
            if packed:part=streams[:,0].copy().reshape(-1)
        if direct:
            if not x.size:count=0
            elif write:
                if page and file.is_file():
                    # Requests run serially. Check warm H17 bytes before reusing cold H17.
                    prior=np.memmap(file,mode='r',dtype='uint8')
                    assert np.array_equal(prior,part),key
                    del prior
                elif mem()<16:direct=False
                elif replicated:
                    try:
                        with file.open('xb') as f:part.tofile(f)
                    except FileExistsError:pass
                else:part.tofile(file)
            elif file.is_file():
                assert file.stat().st_size==part.size,(key,file.stat().st_size,part.size)
                f=np.memmap(file,mode='r',dtype='uint8')
                ref=np.broadcast_to(f.reshape(-1,1,4096),(x.size//16384,4,4096)) if packed else f
                raw=x.reshape(ref.shape)
                count=0 if np.array_equal(ref,raw) else int(np.count_nonzero(ref!=raw))
                del ref,f
            else:direct=False
        push(key=key,dtype=str(v.dtype),shape=list(v.shape),size=x.size,sha=sig,direct=direct,packed=packed,delta=count)
    def state(layer,before):
        prefix=('start' if before else 'end')+str(int(layer.layer_idx))+'_'
        att=get_forward_context().attn_metadata
        if isinstance(att,list):att=att[0]
        for gdn,mod in ((True,getattr(layer,'linear_attn',None)),(False,layer.ple)):
            if mod is None:continue
            meta=att.get(mod.prefix)
            idx=getattr(meta,'prefill_state_indices' if gdn else 'state_indices_tensor',None)
            valid=getattr(meta,'prefill_has_initial_state' if gdn else 'has_initial_states_p',None)
            if before and (valid is None or not bool(valid.flatten()[0].item())):continue
            assert idx is not None and idx.numel()==1,(prefix,gdn,repr(idx)[:100])
            i=int(idx.flatten()[0].item())
            assert 0<=i<mod.kv_cache[0].shape[0]
            conv=mod.kv_cache[0][i]
            if not is_conv_state_dim_first():conv=conv.transpose(-1,-2)
            if gdn:
                digest(prefix+'gdn_conv',conv[..., :mod.conv_kernel_size-1])
                digest(prefix+'gdn_ssm',mod.kv_cache[1][i])
            else:
                cap=mod.conv_state_len+mod.num_spec_tokens
                digest(prefix+'ple_conv',conv[..., -cap:][..., :mod.conv_state_len])
        if before or getattr(layer,'linear_attn',None) is not None:return
        a=layer.self_attn
        def pages(label,cache,table,rows):
            d=cache.shape[1];m=(rows+d-1)//d
            p=table[0,:m].long().contiguous()
            assert p.numel()==m and int(p.min())>=0 and int(p.max())<cache.size(0)
            for i in range(0,m,12):
                val=t.index_select(cache,0,p[i:i+12]).flatten(0,1)[:rows-i*d]
                digest(prefix+label+str(i),val)
        meta=att[a.layer_name]
        pages('kv',a.kv_cache.transpose(1,2),meta.block_table,inp)
        ind=a.indexer
        r,c=ind._metadata()
        pages('index',ind.compressed_key_cache.kv_cache,c.block_table,inp//ind.compress_ratio)
        ring=ind.raw_key_cache.kv_cache
        physical=int(r.block_table[0,0].item())
        assert 0<physical<ring.size(0)
        # Reused prefixes may not populate completed groups in a circular scratch
        # ring. Compare full ring only on an equal post-prefix trajectory.
        digest(prefix+'ring',ring[physical])
    def guarded(fn,*a):
        try:fn(*a)
        except Exception as e:
            push(error=type(e).__name__,reason=str(e)[:160],where=traceback.format_exc()[-490:])
    layer=M.Qwen4ExpDecoderLayer; model=M.Qwen4ExpModel
    orig=layer.forward;top=model.forward
    def wrap(self,*a,**kw):
        if not k7_routes.tag or k7_routes.remaining<=0:return orig(self,*a,**kw)
        left=int(k7_routes.remaining)
        pos=kw['positions'];act=min(pos.shape[-1],left)
        if int(self.layer_idx)==0:
            guarded(digest,'positions',pos[...,:act])
            for key in ('input_ids','ngram_context','hidden_states'):
                v=kw.get(key)
                if v is None:continue
                if key=='hidden_states':
                    start=v.size(0)*rank if kw.get('hc_sequence_parallel',False) else 0
                    v=v[:max(0,act-start)]
                if key=='input_ids':v=v[:act]
                guarded(digest,key,v)
        final=act==left
        if final:guarded(state,self,True)
        ret=orig(self,*a,**kw)
        if final:guarded(state,self,False)
        return ret
    def full(self,*a,**kw):
        nonlocal chunk
        if not k7_routes.tag or k7_routes.remaining<=0:return top(self,*a,**kw)
        chunk+=1
        left=int(k7_routes.remaining)
        def raw_inputs():
            pos=kw.get('positions',a[1] if len(a)>1 else None)
            active=min(left,pos.shape[-1])
            v=kw.get('inputs_embeds',a[3] if len(a)>3 else None)
            if v is not None:digest('raw_embed',v[:active])
            deep=kw.get('deepstack_input_embeds')
            if deep is not None:
                for idx in range(len(deep)):
                    z=deep[f'deepstack_input_embeds_{idx}']
                    digest('deep_'+str(idx),z[:active])
        guarded(raw_inputs)
        result=top(self,*a,**kw)
        def record():
            hidden,aux=result if isinstance(result,tuple) else (result,[])
            act=min(hidden.size(0),left)
            for i,v in enumerate([hidden,*aux]):
                guarded(digest,'output'+str(i),v[:act])
            push(actual=act,remaining=left,outputs=1+len(aux))
        guarded(record)
        return result
    model.forward=full;layer.forward=wrap
    def close():
        layer.forward=orig;model.forward=top
        push(done=True,mem=mem());out.close()
    return close
