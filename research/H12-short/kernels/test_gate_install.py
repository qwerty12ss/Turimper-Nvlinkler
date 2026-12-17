"""CPU-only sandbox and API checks. No sibling engine writes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from gate_install import *
from unittest.mock import patch
from types import SimpleNamespace
import torch
import gate16_runtime as live
assert not torch.cuda.is_initialized()
tmp=HERE/'sandboxes'
tmp.mkdir(exist_ok=True)
modes=dict(top=138,joint=838,rate=111)
s=candidate('sum','auto');m=candidate('mem','auto')
tests=0
native=live.settings()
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
    for code,flip,n,depth,cache in variants():
        x=dict(code=code,warps=n,depth=depth,flip=flip,cache=cache,native=native,keep=4)
        delta=files_for(d,x)
        store_gate(d,delta,x)
        assert before(d,ROLL,FILES)==x
        assert 'CONFIG=None' not in (d/GATE_HELP).read_text()
        assert 'try_gate(self, x)' in (d/GATE).read_text()
        assert 'initialize_gate(model,pool)' in (d/K7).read_text()
        undo_gate(d);tests+=1
        assert all((d/k).read_bytes()==(REF/k).read_bytes() for k in BASELINE)
    undo4(d,'keep8')
    x.update(keep=0)
    delta=files_for(d,x);store_gate(d,delta,x)
    undo_gate(d);tests+=1
    undo4(d,'pairmix')
    undo3(d);rollback(d);restore(d);undo(d)
    for n in names:assert (d/n).read_bytes()==(REF/n).read_bytes()
tmp.rmdir()

# Validate binding, native projection preflight and fallback behavior with CPU tensors.
class Fake:
    bias=None
    is_unquantized=True
    out_dtype=None
    weight=torch.full((256,2048),0.,dtype=torch.float16)
    def __call__(self,x):return x.new_zeros((8,256)),None
refs=[Fake() for i in range(40)]
pending={id(m):(i,m,m.weight.data_ptr()) for i,m in enumerate(refs)}
x=torch.zeros((8,2048),dtype=torch.float16)
live.CONFIG=dict(code=601080,warps=1,native=native)
assert live.try_gate(refs[0],x) is None
live._pool=SimpleNamespace(hot=SimpleNamespace(live=True))
live._live.update(pending)
assert live.try_gate(refs[0],x) is None
live._pool.hot.live=False
assert live.try_gate(refs[0],x) is None
with patch.object(live,'eligible',lambda m,x:True),patch.object(torch.cuda,'is_current_stream_capturing',lambda:True):
    with patch.object(live,'_run',lambda x,w:x.new_zeros((8,256))):
        live._validate(pending)
        for m in refs:assert torch.equal(live.try_gate(m,x),m(x)[0])
        assert live._graph==set(range(40))
    with patch.object(live,'_run',lambda x,w:x.new_full((8,256),-0.)):
        try:live._validate(pending)
        except RuntimeError as err:assert 'bitdiff' in str(err)
        else:raise AssertionError('signed zero escaped bit check')
assert not torch.cuda.is_initialized()
print(tests,'gate rollback and strict positive and negative checks passed')
