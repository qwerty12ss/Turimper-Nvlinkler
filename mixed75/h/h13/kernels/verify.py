"""Offline-only checks, never load a CUDA library."""
from generate import HERE, SRC, BASE, verify
from pathlib import Path
from types import SimpleNamespace
import subprocess as sp
import hashlib, ast, json, os, re, contextlib, io, functools

def run(*a,stdin=None):
    return sp.check_output(a,input=stdin,text=True,cwd=HERE)
def resources(so):
    s=run('cuobjdump','-res-usage',so)
    r=re.findall(r'Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',s)
    names=run('c++filt',stdin='\n'.join(x[0] for x in r)+'\n').splitlines()
    return {nm.split('(')[0].removeprefix('void '):(row[0],*map(int,row[1:])) for nm,row in zip(names,r)}
@functools.lru_cache(maxsize=2)
def code_for(path):
    # Shared objects include an empty fatbin as well as the actual device code.
    # A full dump avoids the -fun warning on the empty fatbin.
    code=run('cuobjdump','-sass',path)
    return {f.splitlines()[0].strip():f for f in code.split('Function : ')[1:]}
def info(path,name,res,log=None):
    sym,reg,st,shared,loc=res[name]
    if log is not None:
        prop=log.split('Function properties for '+sym+'\n')[1].splitlines()[0]
        assert '0 bytes spill stores, 0 bytes spill loads' in prop, (name,prop)
    assert st==loc==0
    code=code_for(path)[sym]
    words=re.findall(r'/\* 0x([\da-f]{16}) \*/',code)
    assert len(words)>50 and len(words)%2==0
    sig=hashlib.sha256(b''.join(int(s,16).to_bytes(8,'little') for s in words)).hexdigest()
    return dict(registers=reg,shared=shared,stack=st,local=loc,instructions=len(words)//2,sass=sig)
def dispatch():
    source=(HERE/'qsa/h11qsa.py').read_text()
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=='score') or
               (isinstance(n,ast.Assign) and n.targets[0].id in ('_H13_CODES','_H13_CFG','seen12')) or
               (isinstance(n,ast.If) and '_H13_CFG' in ast.unparse(n))]
    class Mock:
        def __init__(self,sh,dt=2):self.shape,self.dtype=sh,dt
        def stride(self,d):return {0:512,1:128,-1:1}[d]
        def numel(self):
            import math
            return math.prod(self.shape)
        def data_ptr(self):return 0
        def is_contiguous(self):return True
    for b in (3,4,5):
        for s in (3,4,5):
            out=[]
            env=dict(_h13_os=SimpleNamespace(environ={'H13_QSA_B':str(b),'H13_QSA_S':str(s)}),
                     torch=SimpleNamespace(float16=2,int32=3,int64=4,float32=5),twelve='run12',tail='run11',
                     issue=lambda *args:out.append(args))
            exec(compile(tree,'h11qsa.py','exec'),env)
            for rank in (-1,0,1):
                for order in (0,1):
                    env['score'](Mock((8,4,128)),Mock((1,576,1,128)),Mock((1,1),3),Mock((8,),3),
                        Mock((8,576),5),576,rank,Mock((8,1,128)),Mock((8,),4),Mock((8,16),3),order)
                    if order==0:
                        assert out[-1][0]=='run12' and out[-1][-1]=={3:29,4:19,5:28}[b if rank==-1 else s]
                    else:assert out[-1][0]=='run11'
def check():
    verify()
    run('sha256sum','-c','manifest.sha256')
    rows={}
    for rel,kernels,log in [('qsa/qsa12.so',['run12'],'qsa13.log'),('reg64/h12_pairmix.so',['paired13','paired2'],'bounded.log')]:
        h=BASE/Path(rel).name
        x=HERE/rel
        exports=run('nm','-D','--defined-only',x)
        assert all((' T '+k+'\n') in exports for k in kernels)
        a,b=resources(h),resources(x)
        log=(HERE/log).read_text()
        names={'h13::merge13<0, 0, 0, 1>':(64,16384),'h2::grouped2<1, 1, 8, 2>':(64,4096)} if rel.startswith('reg') else {
          f'score11<{s}, {w}, true, true, true, true>':(59,8704+w*4352) for s in ('false','true') for w in (3,4,5)}
        for name,(reg,sm) in names.items():
            n=info(x,name,b,log)
            assert n['registers']==reg and n['shared']==sm
            old=None
            if name in a:
                old=info(h,name,a)
                if name.startswith('h13::'):assert old['registers']==65
                else: assert old['sass']==n['sass'],name
            rows[name]=dict(R6=old,candidate=n)
    with contextlib.redirect_stdout(io.StringIO()):dispatch()
    for f in list(HERE.glob('*.py'))+[HERE/'qsa/h11qsa.py',HERE/'reg64/mixwrap.py']:
        compile(f.read_text(),str(f),'exec')
    (HERE/'resources.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('Offline OK. R6 QSA(4) and W2 SASS retained. CUDA not run.')
if __name__=='__main__':check()
