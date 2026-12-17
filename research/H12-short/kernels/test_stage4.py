from stage4_install import *
import gen_pairmix,gen_stride13
from types import SimpleNamespace
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
modes=dict(top=138,joint=838,rate=111)
s=candidate('sum','auto');m=candidate('mem','auto')
with tempfile.TemporaryDirectory(dir=tmp) as t:
    d=Path(t)
    names=(FUSED,'mixwrap.py','mixed.py','libmixed2.so','route75.so',CHOICE,RUN,TOP,SITE+'select7_exact.so',CACHE,'runtime')
    for n in names:
        (d/n).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REF/n,d/n)
    (d/'STOP').touch()
    files=plan(d,s,m);commit(d,files,dict(sum=s,mem=m))
    news=generate(d,modes);apply(d,news,modes)
    key=pick();delta=prepare(d,key);save(d,delta,key)
    info=selected('combine')
    change=prepared(d,info);save3(d,change,info)
    configs=[]
    for k,p,*_ in gen_pairmix.variants():
        configs.append(dict(info,stage='pairmix',merged=110000+p if p else 100,grouped=k))
    for k,*_ in gen_stride13.variants():
        configs.append(dict(info,stage='stride13',merged=k))
    stops=[]
    for index,cfg in enumerate(configs):
        patch=prepared4(d,cfg);save4(d,patch,cfg)
        for n,b in patch.items():assert (d/n).read_bytes()==b
        if index<8:
            alt=dict(stage='keep8',mode=index+1)
            upd=prepared4(d,alt);save4(d,upd,alt)
            for n,b in upd.items():assert (d/n).read_bytes()==b
            # Exercise stream, layer, metadata and source identity checks without torch or CUDA.
            code=upd[RHELP].decode().replace('import torch','')
            helpers={}
            exec(compile(code,RHELP,'exec'),helpers)
            one=SimpleNamespace(data_ptr=lambda:100)
            two=SimpleNamespace(data_ptr=lambda:200)
            pool=SimpleNamespace(hot=SimpleNamespace(live=False))
            called=[]
            helpers['_api']=SimpleNamespace(fill=lambda l,s:called.append((l,s)) or 0)
            helpers['_pool']=pool
            helpers['torch']=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda:SimpleNamespace(cuda_stream=42)))
            finish=helpers['finish_cache']
            assert not finish(pool,3,one,two)
            ctx=[3,None,(3,100,200,42)]
            helpers['_active'].set(ctx)
            try:finish(pool,4,one,two)
            except AssertionError:pass
            else:raise RuntimeError('wrong layer passed')
            assert finish(pool,3,one,two) and ctx[2] is None
            assert called==([(3,42)] if index<2 else [])
            assert not finish(pool,3,one,two)
            undo4(d,'keep8')
            for n in ('mixed.py',RHELP):assert (d/n).read_bytes()==news[n]
        undo4(d,cfg['stage'])
        for n,b in change.items():assert (d/n).read_bytes()==b
    undo3(d);rollback(d);restore(d);undo(d)
    for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()
print(len(configs),'projection and 8 route overlay upgrades and rollback checks passed')
