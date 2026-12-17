from stripe_install import *
import gen_pairmix,gen_stride13
from unittest.mock import patch
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
modes=dict(top=138,joint=838,rate=111)
s=candidate('sum','auto');m=candidate('mem','auto')
tests=0
with tempfile.TemporaryDirectory(dir=tmp) as t:
    d=Path(t)
    names=(FUSED,'mixwrap.py','mixed.py','libmixed2.so','route75.so',CHOICE,RUN,TOP,SITE+'select7_exact.so',CACHE,'runtime','profiles/512.json','mix.json')
    for n in names:
        (d/n).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REF/n,d/n)
    (d/'STOP').touch()
    files=plan(d,s,m);commit(d,files,dict(sum=s,mem=m))
    news=generate(d,modes);apply(d,news,modes)
    key=pick();delta=prepare(d,key);save(d,delta,key)
    info=selected('combine')
    change=prepared(d,info);save3(d,change,info)
    configs=[None]
    for k,p,*_ in gen_pairmix.variants():
        if not any(z and z['merged']==(110000+p if p else 100) for z in configs):
            configs.append(dict(info,stage='pairmix',merged=110000+p if p else 100,grouped=k))
    configs.append(dict(info,stage='stride13',merged=next(gen_stride13.variants())[0],grouped=41610))
    for cfg in configs:
        if cfg:
            delta4=prepared4(d,cfg);save4(d,delta4,cfg)
        # Scope the fixture to synthetic, unmeasured settings. Production path always calls validated().
        with patch.object(W,'validated',return_value=cfg):
            ctl=W.config(d)
            mm,g=ctl['merged'],ctl['grouped']
            if mm==110002:mm,g=100,41610
            extra=20000 if mm==110001 else 0
            cases=[(k+extra,g) for k,*_ in variants(13)]+[(mm,k+extra) for k,*_ in variants(2)]
            cases+=[(next(variants(13))[0]+extra,next(variants(2))[0]+extra)]
            for i,(up,down) in enumerate(cases):
                if cfg and i not in (0,25,50):continue
                v=dict(info,merged=up,grouped=down,control=ctl)
                delta5=prepared5(d,v);save5(d,delta5,v)
                for n,b in delta5.items():assert (d/n).read_bytes()==b
                text=(d/'mixwrap.py').read_text()
                assert ' rc='+target(13,up)+'(' in text and ' rc='+target(2,down)+'(' in text
                undo5(d);tests+=1
            for code in (500004,501634,530294):
                for down in (g,next(variants(2))[0]+extra):
                    v=dict(info,merged=code+(50000 if extra else 0),grouped=down,control=ctl)
                    change5=stripe_files(d,v);store_stripe(d,change5,v)
                    for n,b in change5.items():assert (d/n).read_bytes()==b
                    text=(d/'mixwrap.py').read_text()
                    assert ' rc=h12_stripes.stripe13_call(' in text and ' rc='+target(2,down)+'(' in text
                    revert_stripe(d);tests+=1
        if cfg:undo4(d,cfg['stage'])
        for n,b in change.items():assert (d/n).read_bytes()==b
    undo3(d);rollback(d);restore(d);undo(d)
    for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()
print(tests,'word and stripe upgrades and rollback checks passed')
