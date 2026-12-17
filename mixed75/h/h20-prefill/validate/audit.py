"""Inject real byte changes into the offline state comparator and the full-vocab KL test."""
import numpy as np,sys,json,os,ast,hashlib,tempfile,types
from pathlib import Path
src=Path(__file__).resolve().parents[1]
def check_store(base):
    tree=ast.parse((src/'src/watch20.py').read_text())
    body=next(x for x in ast.walk(tree) if getattr(x,'name','')=='digest')
    class Tensor:
        dtype=np.dtype('float16')
        def __init__(self,a):self.a=a;self.shape=a.shape
        def size(self,d):return self.a.shape[d]
        def ndim(self):return self.a.ndim
        ndim=property(ndim)
        def detach(self):return self
        def contiguous(self):return self
        def view(self,d):self.x=self.a.view(d);return self
        def cpu(self):return self
        def numpy(self):return self.x
    log=[]
    env=dict(np=np,t=types.SimpleNamespace(Tensor=Tensor,float16=np.dtype('float16'),uint8=np.uint8),hashlib=hashlib,push=lambda **kw:log.append(kw),chunk=1,inp=131072,n=131072,root=base/'audit',mem=lambda:40)
    exec(compile(ast.Module(body=[body],type_ignores=[]),'watch20-digest','exec'),env)
    def digest(first,rank,key,x):
        d=base/f'anchor{rank}-131072-131072'
        d.mkdir(exist_ok=True)
        env.update(write=first,rank=rank,anchor=d)
        env['digest'](key,Tensor(x))
        return log[-1]
    a=np.zeros((32,8192),dtype=np.float16)
    for k in ['hidden_states','output0','raw_embed','end1_kv0']:
        for rank in [0,1]:digest(True,rank,k,a)
        for rank in [0,1]:
            r=digest(False,rank,k,a)
            assert r['direct'] and not r['delta']
            b=a.copy();b[3,::2048]=-0.
            u=digest(False,rank,k,b)
            assert r['sha']!=u['sha'] and (u['delta']==4 or not u['direct'])
    env.update(inp=524288,n=524288)
    for rank in [0,1]:
        d=base/f'anchor{rank}-524288-524288'
        d.mkdir()
        for key in ['end3_kv0','end3_index12']:
            env.update(chunk=114,n=524288)
            assert digest(True,rank,key,a)['direct']
            env.update(chunk=1,n=1280)
            assert digest(True,rank,key,a)['direct']
            assert digest(False,rank,key,a)['delta']==0
            assert not digest(False,rank,key,b)['direct']
            assert len(list(d.glob('page-'+key+'-*.dat')))==1
    print('PASS 512K duplicate cold and warm pages, two ranks, signed-zero perturbation')
    print('PASS storage, replicated HC, shared output, two ranks, FP16 +0/-0')
def check_kl(base):
    env={'__file__':str(base/'kl.py'),'__name__':'audit'}
    (base/'trace-path').write_text(str(base))
    exec(compile((src/'validate/kl.py').read_text(),'kl.py','exec'),env)
    for d in ['a','b']:
        p=base/d;p.mkdir()
        (p/'ids.json').write_text('[0,0]')
        a=np.zeros(248320,dtype=np.float16)
        np.save(p/'first.npy',a)
        for rank in ('0','1'):
            (p/(rank+'.lengths')).write_bytes(bytes([1]))
            a[:124160].tofile(p/(rank+'.raw'))
    compare=env['compare']
    r=compare('a','b')
    assert r['same_bits']==2 and r['max']==0.
    a[124159]=-0.;a[:124160].tofile(base/'b/1.raw')
    r=compare('a','b')
    assert r['same_bits']==1 and r['max']==0.
    a[124159]=-1.;a[:124160].tofile(base/'b/1.raw')
    r=compare('a','b')
    assert r['same_bits']==1 and r['max']>0 and r['changed_logits']==1 and not r['bad_argmax']
    print('PASS full vocabulary 248320, last logit on rank 1, equal argmax, changed sign and finite KLD')
with tempfile.TemporaryDirectory() as d:
    check_store(Path(d));check_kl(Path(d))
