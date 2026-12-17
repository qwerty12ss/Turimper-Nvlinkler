"""Install a validated activation fusion over --rate. Stopped isolated copies only."""
from upgrade import *
MERGE='.h12-merge'
def pick():
    q=HERE/'merge-results'
    signed=set()
    for line in (q/'pass.sha256').read_text().splitlines():
        sha,path=line.split()
        assert (HERE/path).resolve().is_relative_to(HERE)
        assert sha==digest((HERE/path).read_bytes())
        signed.add(path)
    assert {'merge.so','merge.py','merge.cu','bench.py','rate.so','cross.py'}<=signed
    table=json.loads((q/'choice.json').read_text())
    name=table['selected'];assert name!='unchanged'
    item=table['scores'][name]
    assert item['holdout_median']>=8 and item['holdout_positive']>=10 and item['wins']>=156
    key=item['code']
    assert 100<=key%1000<200,'arithmetic path only'
    for fn,n in (('checks.csv',18),('screen-checks.csv',6),('activation.csv',2)):
        rows=[r for r in csv.DictReader(open(q/fn)) if (r.get('variant')==name or r.get('method')=='0')]
        assert len(rows)==n and all(int(r['bitdiff'])==0 for r in rows)
        assert {int(r['gpu']) for r in rows}=={3,4}
    return key
def prepare(d,key):
    real(d)
    assert not (d/MERGE).exists()
    assert key in [n+100+10*l+f for n in (0,1000) for l in range(5) for f in range(2)]
    for folder in (BKP,BACK):
        p=d/folder/'manifest.json'
        assert p.resolve()==p
        z=json.loads(p.read_bytes())
        name=FUSED if folder==BKP else 'mixwrap.py'
        if folder==BACK:assert z['choice']['rate']==111
        record=next(r for r in z['files'] if r['path']==name)
        assert digest((d/name).read_bytes())==record['after']
    f=(d/FUSED).read_text()
    f=once(f,'SM75 D W2 8x128 split=1 separate SiLU K7',f'H12 W13 fused SiLU {key} W2 8x128 K7')
    f=once(f,"""            both=x.new_empty((64,512))
            mixwrap.run(plan,slots,offset,x,w1,self.quant_config.w1_scale,weights,both,both,split=4)
            torch.ops._C.silu_and_mul(act,both)""","""            mixwrap.h12merged(plan,slots,offset,x,w1,self.quant_config.w1_scale,weights,act)""")
    m=(d/'mixwrap.py').read_text()
    m+=f"""
h12merge=ct.CDLL(str(Path(__file__).resolve().with_name('h12_merge.so')))
h12merge.merge13_call.argtypes=[P]*3+[I]+[P]*9+[I,P]
def h12merged(plan,mapped,off,x,w8,s8,weights,act):
 w4,s4,g=weights[:3]
 assert x.shape==(8,2048) and act.shape==(64,256) and x.dtype==act.dtype==s8.dtype==torch.float16
 assert w8.shape==(256,128,2048) and s8.shape==(256,16,512) and w4.shape[1:]==(128,1024) and s4.shape[1:]==(128,512) and s4.element_size()==1
 assert g.dtype==torch.float32 and mapped.dtype==torch.int32 and plan[1].numel()>=6
 args=(x,w8,s8,w4,s4,g,act)
 assert all(u.is_contiguous() and u.is_cuda and u.device==x.device for u in args)
 rc=h12merge.merge13_call(plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,*(a.data_ptr() for a in args),None,None,{key},torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(('H12 merge13',rc))
"""
    files={FUSED:f.encode(),'mixwrap.py':m.encode(),'h12_merge.so':(HERE/'merge.so').read_bytes()}
    for n,b in files.items():
        p=d/n
        assert p.resolve()==p and not p.is_symlink()
        if n.endswith('.py'):compile(b,n,'exec')
        else:assert not p.exists()
    return files
def save(d,files,key):
    try:
        base.BKP=MERGE
        base.commit(d,files,dict(merged=key))
    finally:base.BKP=BKP
def rollback(d,dry=False):
    real(d);q=d/MERGE
    assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_text())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in (FUSED,'mixwrap.py','h12_merge.so') and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path);a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:rollback(d,x.dry_run);print('H12 merge restore',x.dry_run)
    else:
        key=pick();files=prepare(d,key)
        if not x.dry_run:save(d,files,key)
        print('H12 fused arithmetic',key,'dry' if x.dry_run else 'installed')
