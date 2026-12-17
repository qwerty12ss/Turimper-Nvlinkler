from pathlib import Path
import os,json,shutil,secrets,sys,hashlib,tempfile
F=Path(__file__).resolve().parent
base=Path(os.environ['Z'])
W=base.parent/'tp2-moe24-1217'
Y=Path(os.environ['Y']);U=Y/'lab';raw=Path((U/'root').read_text().strip()) if (U/'root').exists() else None
def change(name,a,b):
    dest=W/name
    assert dest.resolve().is_relative_to(W)
    s=dest.read_text()
    assert s.count(a)==1,(name,a)
    s=s.replace(a,b)
    compile(s,str(name),'exec');dest.write_text(s)
def stage():
    assert not W.exists() and (base/'STOP').exists() and not (base/'state/key').exists()
    def skip(d,files):
        if Path(d)==base:return [f for f in files if f in ('state','engine.log','profile15') or f.endswith(('.log','.jsonl','.pstats'))]
        return [f for f in files if f=='__pycache__']
    shutil.copytree(base,W,symlinks=True,ignore=skip)
    (W/'state').mkdir();(W/'state/mode').write_text('B')
    (W/'runtime').write_text(str(W/'.build')+'\n')
    change('serve.py','state, 18767,','state, 18784,')
    patch_sources()
    setup_private()

def patch_sources():
    import patch23; patch23.setup(change)
    change('active14.py','    pp17.begin(cfg)','    pp17.begin(cfg)\n    import pp20; pp20.begin(cfg,r)')
    change('active14.py','    pp17.finish()','    import pp20; pp20.finish()\n    pp17.finish()')
    change('mixed.py',' z=radix.invoke(weights,x,ids,prob,m,stable_rows=live) if weights and not defer else None',''' import pp20
 if weights and not defer and pp20.special(l,x,ids,prob,live):
  z=radix.invoke(weights,x,ids,prob,m,stable_rows=live,moe_sum=pp20.raw)
 else:z=radix.invoke(weights,x,ids,prob,m,stable_rows=live) if weights and not defer else None''')
    change('repeat75.py','def sort_routes(rows, experts, padded_count, tile, count):','''def sort_routes(rows, experts, padded_count, tile, count):
    import pp20
    return pp20.sort(rows,experts,padded_count,tile,count,_old)
def _old(rows, experts, padded_count, tile, count):''')
    h='.build/site/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py'
    change(h,'        moe_fused_mul_sum(\n            inputs=buffers["down_output"].view(*topk_ids.shape, -1),','''        if part is not None and part.ndim==3:
            import pp20
            assert prefilter is not None and valid_tokens is None and not self.w2_applies_router_weights
            pp20.join(part,buffers["down_output"],original_routes,mixed.bank[layer][1],topk_weights,output)
            return
        moe_fused_mul_sum(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),''')
    change('.build/site/vllm/model_executor/layers/fused_moe/runner/moe_runner.py','            result = shared_output + fused_output','            if shared_output.shape[0]==4608:\n                import pp20\n                result = pp20.jadd(shared_output,fused_output)\n            else:\n                result = shared_output + fused_output')

def setup_private():
    U.mkdir(exist_ok=True);raw=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='prefill20-'));(Y/'raw').symlink_to(raw)
    for name in ['root','trace-path']:(U/name).write_text(str(raw))
    (W/'trace14dir').write_text(str(raw))
    for name in ['kl.py','collect.py']:shutil.copyfile(F/'validate'/name,U/name)
    shutil.copyfile(F/'hw_capture.py',U/'hw_capture.py')
    for name in ['pp20','extras','hc20','blas20','act20','watch20','n20','hcn20','warm20','short20','policy20','plan24']:
        shutil.copyfile(F/'src'/(name+'.py'),W/(name+'.py'))
    for name in ['mix','d3live','h2live','half20','mirror','zero','lt20','short1280','short1792','short2048','c24','partition']:
        shutil.copyfile(Y/(name+'.so'),W/(name+'.so'))
    print('staged',W)
if __name__=='__main__':stage()
