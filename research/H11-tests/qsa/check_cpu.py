"""Read-only static baseline plus throwaway private sandboxes. No GPU imports."""
from pathlib import Path
import tempfile,hashlib,random,json,ast
import install as i
def require_fail(f):
    try:f()
    except (ValueError,RuntimeError,AssertionError):return
    raise AssertionError('missing failure')
def slots():
    # A two-party pause after the i-th write prevents writing i+2 before
    # every reader has consumed i. Exercise all orderings through 20 layers.
    seen=set()
    def dfs(a,b):
        if (a,b) in seen:return
        seen.add((a,b))
        # even = about to write local slot, odd = waiting/reading peer slot
        for rank,phase,peer in ((0,a,b),(1,b,a)):
            if phase==40 or (phase%2 and peer<phase):continue
            if phase%2==0 and phase>=4:assert peer>=phase-2
            if rank:dfs(a,b+1)
            else:dfs(a+1,b)
    dfs(0,0)
    assert (40,40) in seen
    return len(seen)
def tails():
    covered=0
    for p in (64,128,576,1024):
        for base0 in (0,4*p,131072,262144,524288):
            for delta in range(-9,10):
                base=base0+delta
                if base<0:continue
                for rank in (-1,0,1):
                    for depth in range(8):
                        history=base//4;visible=(base+depth+1)//4
                        def mine(index):return rank<0 or ((index//p)&1)==rank
                        def local(index):return index if rank<0 else index//(p*2)*p+index%p
                        def global_id(index):return index if rank<0 else (index//p*2+rank)*p+index%p
                        extra=[j for j in (history,history+1) if mine(j) and 4*j+3-base<=depth]
                        assert extra==[j for j in range(history,visible) if mine(j)]
                        assert all(global_id(local(j))==j for j in extra)
                        covered+=1
    return covered
def test():
    raws=i.original()
    root=i.HERE/'sandboxes'
    root.mkdir(exist_ok=True)
    require_fail(lambda:i.assert_lab(i.REF))
    require_fail(lambda:i.assert_lab(i.HERE.parents[2]/'local-model-router/qwen4-mixed75-h10-apc'))
    with tempfile.TemporaryDirectory(dir=root) as work:
        d=Path(work)
        for f,b in raws.items():
            (d/f).parent.mkdir(parents=True,exist_ok=True)
            (d/f).write_bytes(b)
        require_fail(lambda:i.assert_lab(d))
        (d/'STOP').touch()
        for code in (1,2,4,3,5,6,7,0):
            enabled={p for n,p in enumerate([8,9,11]) if code&(1<<n)}
            i.install(d,enabled,0,49152,True)
            i.validate(d)
            for name in (i.OPS,i.CG,i.QSA):
                b=(d/name).read_bytes()
                compile(b,name,'exec')
                assert ((b!=raws[name])==(8 in enabled if name==i.OPS else (9 in enabled if name==i.CG else bool(enabled&{9,11}))))
        for f,b in raws.items():assert (d/f).read_bytes()==b
        (d/i.QSA).write_bytes(b'changed')
        require_fail(lambda:i.validate(d))
    root.rmdir()
    print('PASS 8 subsets, exact restore and guards;',slots(),'schedule states;',tails(),'mapping checks')
    for f in i.HERE.glob('*.py'):
        ast.parse(f.read_text(),filename=f.name)
        compile(f.read_bytes(),f.name,'exec')
if __name__=='__main__':test()
