"""CPU-only sandbox and API checks. No sibling engine writes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from gate_install import *
from unittest.mock import patch
from types import SimpleNamespace
import active_install as A
import bank_install as M
import slot5_install as U
from bank_install import *
from active_install import *
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
modes=dict(top=138,joint=838,rate=111)
s=candidate('sum','auto');m=candidate('mem','auto')
tests=0

with tempfile.TemporaryDirectory(dir=tmp) as t:
    d=Path(t)
    names=(GATE,K7,FUSED,'mixwrap.py','mixed.py','libmixed2.so','route75.so',CHOICE,RUN,TOP,SITE+'select7_exact.so',CACHE,'runtime','profiles/512.json','mix.json')
    for n in names:
        (d/n).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REF/n,d/n)
    (d/'STOP').touch()
    files=plan(d,s,m);commit(d,files,dict(sum=s,mem=m))
    news=generate(d,modes);apply(d,news,modes)
    key=pick();delta=prepare(d,key);save(d,delta,key)
    info=selected('combine')
    change=prepared(d,info);save3(d,change,info)
    for k in ('pairmix','keep8'):
        cfg=validated(k)
        delta4=prepared4(d,cfg);save4(d,delta4,cfg)
    init=W.config(d)
    assert init==dict(merged=110001,grouped=111182,keep=4)
    for stage,m0,g in [('pairmix',110001,111182),('words',330014,111182),('words',110001,340014),
                      ('words',330014,340014),('stripes',550004,111182),('stripes',560634,340014)]:
        control=dict(merged=m0,grouped=g,stage=stage)
        cfg=dict(info,merged=m0,grouped=g,control=init)
        initial={stage:cfg} if stage!='pairmix' else {}
        act=dict(info,merged=715110,grouped=g,control=control)
        bc=dict(info,merged=715110,grouped=731010,control=dict(merged=715110,grouped=g,stage='active13'))
        gate=dict(code=601080,flip=0,warps=1,depth=8,cache=0,native=dict(torch='test',cuda='unit',fp16_reduced='0',fp16_acc='0'),keep=4)
        picks=dict(initial,active13=act,bank2=bc,gate16=gate)
        with patch.object(M,'accepted',return_value=cfg),patch.object(M,'winner',return_value=cfg),patch.object(A,'accepted',return_value=cfg),patch.object(A,'winner',return_value=cfg),patch.object(M,'accepted13',return_value=act):
            U.simulate(d,picks)
            U.apply(d,picks)
            U.restore(d)
            try:U.apply(d,dict(picks,gate16=dict(gate,code=99)))
            except AssertionError:U.basic(d)
            else:raise AssertionError('malformed gate escaped validation')
            tests+=1
    U.simulate(d,{})
    U.apply(d,{})
    U.restore(d)
    undo4(d,'keep8')
    undo4(d,'pairmix')
    undo3(d);rollback(d);restore(d);undo(d)
    for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()
print(tests,'staged installation, rollback, forced failure and no-op checks passed')
