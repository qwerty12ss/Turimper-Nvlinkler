"""Private SM75 one-request state fingerprints. Synchronizes; exclude these runs from timing."""
import hashlib
import json

def attach(out):
    import torch
    import k7_routes
    from vllm.forward_context import get_forward_context
    from vllm.models.qwen4_exp.nvidia import model as M
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    rank=torch.distributed.get_rank()
    file=out/f'rank{rank}.jsonl'
    current={}
    undo=[]
    def record(**fields):
        with file.open('a') as f:
            f.write(json.dumps({**current,**fields},separators=(',',':'))+'\n')
    record(status='attached')
    def guarded(f,*args):
        try:
            f(*args)
        except Exception as e:
            import traceback
            record(error=type(e).__name__,line=traceback.extract_tb(e.__traceback__)[-1].lineno)
    def digest(key,tensor,local=None):
        if not isinstance(tensor,torch.Tensor):return
        t=tensor.detach()
        start=None
        if local is not None:
            start=t.shape[0]*rank if local else 0
            t=t[:max(0,current['actual']-start)]
        # Keep allocator impact low. Contiguous CPU view even for cache subviews.
        cpu=t.cpu().contiguous().view(torch.uint8).numpy()
        h=hashlib.sha256(cpu).hexdigest()
        fields=dict(key=key,dtype=str(t.dtype),shape=list(t.shape),sha=h)
        if start is not None and cpu.size and key!='input_ids':
            fields.update(start=start,rows=''.join(hashlib.sha256(row).hexdigest()[:16] for row in cpu))
        record(**fields)
    def state(layer,before):
        prefix='pre_' if before else 'post_'
        att=get_forward_context().attn_metadata
        for gdn,mod in ((True,getattr(layer,'linear_attn',None)),(False,layer.ple)):
            if mod is None:continue
            meta=att.get(mod.prefix)
            idx=getattr(meta,'prefill_state_indices' if gdn else 'state_indices_tensor',None)
            valid=getattr(meta,'prefill_has_initial_state' if gdn else 'has_initial_states_p',None)
            if idx is None or idx.numel()!=1:
                record(unavailable='gdn' if gdn else 'ple')
                continue
            if before and (valid is None or not bool(valid.flatten()[0].item())):continue
            i=int(idx.flatten()[0].item())
            if i<0 or i>=mod.kv_cache[0].shape[0]:
                record(error='slot_out_of_range')
                continue
            state=mod.kv_cache[0][i]
            if not is_conv_state_dim_first():state=state.transpose(-1,-2)
            if gdn:
                digest(prefix+'gdn_conv',state[..., :mod.conv_kernel_size-1])
                digest(prefix+'gdn_ssm',mod.kv_cache[1][i])
            else:
                cap=mod.conv_state_len+mod.num_spec_tokens
                digest(prefix+'ple_conv',state[..., -cap:][..., :mod.conv_state_len])
    def wrap(cls,name,wrapper):
        inherited=name not in vars(cls)
        original=getattr(cls,name)
        def new(self,*a,**kw):
            return wrapper(original,self,a,kw)
        setattr(cls,name,new)
        def restore():
            if getattr(cls,name) is new:
                if inherited:delattr(cls,name)
                else:setattr(cls,name,original)
        undo.append(restore)
    def layer_forward(orig,layer,a,kw):
        pos=kw.get('positions')
        if pos is None or pos.shape[-1]<=128 or torch.cuda.is_current_stream_capturing():
            return orig(layer,*a,**kw)
        n=pos.shape[-1]
        left=int(k7_routes.remaining)
        # 781 below the final boundary, 2304 and 4608 are measured preceding chunks.
        if left<=0 or left>7693:return orig(layer,*a,**kw)
        local=bool(kw.get('hc_sequence_parallel',False))
        current.update(layer=int(layer.layer_idx),kind=str(layer.layer_type),remaining=left,
                       padded=n,actual=min(n,left),sp=local)
        try:
            if layer.layer_idx==0:
                guarded(digest,'positions',pos[...,:min(n,left)])
                guarded(digest,'input_ids',kw.get('input_ids'),False)
                guarded(digest,'ngram_context',kw.get('ngram_context'))
            guarded(digest,'hidden_in',kw.get('hidden_states'),local)
            guarded(state,layer,True)
            result=orig(layer,*a,**kw)
            guarded(state,layer,False)
            for key,x in zip(('hidden_out','mlp_out_shard','injection'),result):
                guarded(digest,key,x,local)
            return result
        finally:current.clear()
    def selected(mod):
        n=current['actual']
        buf=mod.topk_indices_buffer[:n,:mod.indexer.packed_output_width].detach().cpu().contiguous().clone()
        counts=buf[:,-1].tolist()
        if len(counts)!=n or min(counts)<0 or max(counts)>=buf.shape[1]:
            record(unavailable='qsa_selection')
            return
        arr=buf.numpy()
        for row,count in zip(arr,counts):row[count:-1]=0
        digest('qsa_selected',buf,False)
    def sub(name):
        def forward(orig,mod,a,kw):
            if not current:return orig(mod,*a,**kw)
            x=kw.get('hidden_states',a[0] if a else None)
            local=bool(kw.get('already_sequence_parallel',False))
            guarded(digest,name+'_in',x,local)
            y=orig(mod,*a,**kw)
            if name=='qsa': guarded(selected,mod)
            guarded(digest,name+'_out',y,local)
            return y
        return forward
    wrap(M.Qwen4ExpDecoderLayer,'forward',layer_forward)
    wrap(M.Qwen4ExpSparseMoeBlock,'forward',sub('moe'))
    wrap(M.QwenGatedDeltaNetAttention,'forward_cuda',sub('gdn'))
    wrap(M.Qwen4ExpQSAAttention,'forward',sub('qsa'))
    wrap(M.Qwen4ExpPLELayer,'forward',sub('ple'))
    def cleanup():
        for restore in reversed(undo): restore()
        record(status='detached')
    return cleanup
