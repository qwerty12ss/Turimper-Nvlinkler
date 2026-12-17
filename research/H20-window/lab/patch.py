from pathlib import Path
import os,shutil
r=Path(os.environ['R'])
d=Path(os.environ['N'])
b=Path(os.environ['B'])
assert d.name=='tp2-window20-nv-1216' and (d/'STOP').is_file()
shutil.copyfile(r/'lab/nv20.py',d/'nv20.py')
def patch(f,pairs,baseline=True):
    path=d/f
    assert path.resolve().is_relative_to(d.resolve())
    src=((b if baseline else d)/f).read_text()
    for x,y in pairs:
        assert src.count(x)==1,(x,f)
        src=src.replace(x,y)
    compile(src,f,'exec')
    path.write_text(src)
v='.build/site/vllm/model_executor/'
patch(v+'models/qwen2_moe.py',[('        self.expert_gate = expert_gate','''        self.expert_gate = expert_gate
        import re
        match=re.search(r'(?:^|\\.)layers\\.(\\d+)\\.',prefix)
        self.nv20_layer=int(match[1]) if match else -1'''),('            out = F.sigmoid(self.expert_gate(x)[0]) * out','''            if 1<=self.nv20_layer<=38 and x.shape==(8,2048):
                import nv20
                if nv20.extended():
                    return nv20.stage(self.nv20_layer,out,self.expert_gate(x)[0])
            out = F.sigmoid(self.expert_gate(x)[0]) * out''')])
patch(v+'layers/fused_moe/runner/shared_experts.py',[('            self._output_ready_event[idx].record(self._stream)','''            self._output_ready_event[idx].record(self._stream)
            if shared_experts_input.shape==(8,2048):
                import nv20
                if nv20.extended():nv20.event(self._output_ready_event[idx])''')])
patch(v+'layers/fused_moe/runner/moe_runner.py',[('            result = shared_output + fused_output','''            if shared_output.shape==(8,2048):
                import nv20
                result=nv20.finish(shared_output,fused_output) if nv20.extended() else shared_output+fused_output
            else:
                result = shared_output + fused_output''')])
patch('mixwrap.py',[(' rc=h12_pairmix.paired2(',''' import nv20
 if nv20.extended():rc=nv20.down(plan,mapped,off,args)
 else:rc=h12_pairmix.paired2(''')])
patch('gdn_conv.py',[('    hist_update[(32,)](state,x,hist,tokens,indices,*state.stride(),x.stride(0),offsets)','''    import nv20
    if nv20.enabled() and not nv20.os.getenv('NV20_NO_K4'):
        nv20.save(state,x,hist,tokens,indices,offsets)
    else:
        hist_update[(32,)](state,x,hist,tokens,indices,*state.stride(),x.stride(0),offsets)'''),('    prepare_terms[(257,)](history,weight,wide.prepared_tree,A_log,dt_bias,a,b,','''    import nv20
    if nv20.history is not None:
        nv20.launch(history,weight,wide.prepared_tree,A_log,dt_bias,a,b,ssm_state_indices,num_accepted_tokens,
                    terms,initial_state.stride(0),128**-0.5 if scale is None else scale)
    else:
        prepare_terms[(257,)](history,weight,wide.prepared_tree,A_log,dt_bias,a,b,''')],False)
patch('window18.py',[('    print(\'Window18\',key,dict(count),flush=True)',"""    print('Window18',key,dict(count),flush=True)
    import nv20
    nv20.check(key,count)""")],False)
patch('wide.py',[('in ("b","s"):', 'in ("b","s","U","V"):')],False)
