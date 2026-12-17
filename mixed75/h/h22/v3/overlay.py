"""Install on an isolated H20 laboratory, never on a running engine."""
import os,sys,ast,shutil,hashlib
from pathlib import Path
src=Path(__file__).resolve().parent
def install(e,so):
    assert (e/'STOP').exists() and not (e/'state/key').exists()
    staged={}
    def change(file,a,b):
        f=e/file
        assert f.is_relative_to(e) and f.resolve()==f
        s=staged.get(f) or f.read_text()
        if b in s:return
        if s.count(a)!=1:raise RuntimeError(('base mismatch',file,a,s.count(a)))
        staged[f]=s.replace(a,b)
    site='.build/site/vllm/model_executor/'
    change('stage13.py',"    print('H12 P13 setup'", """    import h22_engine
    h22_engine.setup(model)
    print('H12 P13 setup'""")
    change(site+'models/qwen3_dflash2.py','        hidden_states = self.mlp_conv.finish(','''        if getattr(self,'h22_last',False):
            import h22_engine
            hidden_states = h22_engine.before(hidden_states,coefficients)
        hidden_states = self.mlp_conv.finish(''')
    change(site+'models/qwen3_dflash.py','        hidden_states, _ = self.norm(hidden_states, residual)\n        return hidden_states','''        hidden_states, state22 = self.norm(hidden_states, residual)
        if getattr(self.layers[-1],'h22_last',False):
            import h22_engine
            h22_engine.norm(state22,hidden_states)
        return hidden_states''')
    change('transport12.py','        x,r=finish(x,b.base_kernel[1],d[:,1],s,r,n.weight,variant)', '''        if i==4:
            import h22_engine
            x=h22_engine.before(x,d[:,1],s)
        x,r=finish(x,b.base_kernel[1],d[:,1],s,r,n.weight,variant)
        if i==4:h22_engine.norm(r,x)''')
    change('wide.py','        check(d7.tree.propose_tree(','''        import h22_engine
        h22_engine.top(ids,unary,anchor)
        check(d7.tree.propose_tree(''')
    change(site+'layers/logits_processor.py','            k7log.take(logits,lm_head.shard_indices.org_vocab_start_index)','''            import h22_engine
            h22_engine.teacher(hidden_states)
            k7log.take(logits,lm_head.shard_indices.org_vocab_start_index)''')
    change('wide.py','    window18.learn(d7,out,count)','''    import h22_engine
    h22_engine.add(out,path,count)
    window18.learn(d7,out,count)''')
    change('d7.py','        digest17=hashlib.sha256(w17.tobytes()',"""        grant22=dest/'h22.grant'
        seal22=hashlib.sha256(grant22.read_bytes()).digest() if grant22.exists() else b''
        digest17=hashlib.sha256(seal22+w17.tobytes()""")
    change('d7.py','    setup10(req,route21)', '''    setup10(req,route21)
    import h22_engine
    h22_engine.start(dest,pending18)''')
    change('d7.py','def finish():\n    global pending18', '''def finish():
    global pending18
    import h22_engine
    h22_engine.finish()''')
    change('transport12.py','        x,d=split13.launch(9,x,b.kernel_projection.weight,b.base_kernel[0],True)', """        input22=x
        x,d=split13.launch(9,x,b.kernel_projection.weight,b.base_kernel[0],True)
        if i==4:
            import h22_engine
            h22_engine.pre(input22,d)""")
    change('.build/site/vllm/v1/worker/gpu/model_runner.py','            with use_workspace_lane(self._draft_workspace_lane):\n                draft_tokens = self.speculator.propose(', """            import h22_engine
            h22_engine.activate()
            with use_workspace_lane(self._draft_workspace_lane):
                draft_tokens = self.speculator.propose(""")
    change('transport12.py','        x,r=finish(x,a.base_kernel[1],d,None,r,layer.post_attention_layernorm.weight,variant)', """        output22=x
        x,r=finish(x,a.base_kernel[1],d,None,r,layer.post_attention_layernorm.weight,variant)
        if i==4:
            import h22_engine
            h22_engine.attention(output22,r)""")
    change('transport12.py','        h,s=scale16.exchange(gu,mlp)', """        if i==4:h22_engine.gating(gu)
        h,s=scale16.exchange(gu,mlp)""")
    for p in (src/'src').glob('h22_*.py'):staged[e/p.name]=p.read_text()
    for f,s in staged.items():compile(s,str(f),'exec')
    for f,s in staged.items():f.write_text(s)
    shutil.copyfile(so,e/'h22.so')
if __name__=='__main__':install(Path(sys.argv[1]).resolve(),src/'lab/h22.so')
