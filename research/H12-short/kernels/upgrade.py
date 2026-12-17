"""Add validated second-stage changes after install.py --sum --mem, only in a stopped H12 clone.
Restore them with upgrade.py --undo before running install.py --undo. No GPU initialisation."""
import install as base
from install import *
from textwrap import indent
SITE='.build/site/vllm/'
TOP=SITE+'top7.py'
CHOICE=SITE+'select7.choice'
RUN=SITE+'model_executor/layers/fused_moe/runner/moe_runner.py'
RHELP=SITE+'h12route.py'
OPT=SITE+'select7_h12.so'
BACK='.h12-extra'
ALLOW=(TOP,CHOICE,RUN,RHELP,OPT,'mixed.py','mixwrap.py','h12_out.so','h12_rate.so')
def extra(name):
    key='opt' if name in ('top','joint') else name
    d=HERE/(key+'-results')
    hashes={}
    for line in (d/'pass.sha256').read_text().splitlines():
        sha,path=line.split()
        assert path==Path(path).name
        assert sha==digest((HERE/path).read_bytes()),path
        hashes[path]=sha
    assert {key+'.so',key+'.py',key+'.cu','extra.py','bench.py'}<=set(hashes)
    table=json.loads((d/'choice.json').read_text())
    if key=='opt':
        names=[z for z in table if z.startswith('top_' if name=='top' else 'fused_')]
        assert len(names)==1
        variant=names[0];info=table[variant]
        assert info['passed'] and info['floor']>0.015 and info['wins']>=75
    else:
        variant=table['selected']
        assert variant!='unchanged',key+' did not pass'
        info=table['scores'][variant]
        assert info['median']>=6 and info['floor']>=-5 and info['positive']>=15
        assert info['wins']>=(133 if key=='out' else 156)
    rows=[r for r in csv.DictReader(open(d/'checks.csv')) if r['variant']==variant]
    assert len(rows)==(2 if key=='opt' else 18)
    assert all(int(r['bitdiff'])==0 for r in rows) and {int(r['gpu']) for r in rows}=={3,4}
    return info['codes'] if key=='out' else info['code']
def ensure(d):
    real(d)
    m=d/BKP/'manifest.json'
    assert m.resolve()==m and m.is_file()
    info=json.loads(m.read_text())
    assert info['choice']['sum']['sumchoice']==22128
    assert all((d/r['path']).resolve()==d/r['path'] and digest((d/r['path']).read_bytes())==r['after'] for r in info['files'])
    assert not (d/BACK).exists()
    return info['choice']
def generate(d,signals):
    original=ensure(d)
    assert set(signals)<=set(('top','joint','out','rate')) and signals
    files={}
    if 'out' in signals or 'rate' in signals:
        assert (original['mem']['mix13'],original['mem']['mix2'])==(3,6)
        mix=(d/'mixwrap.py').read_text()
        init=''
        proj='[P]*3+[I]+[P]*8+[I,P]'
        if 'out' in signals:
            a,b=signals['out']
            assert a in (1,2,4,11,12,14)
            assert b in [r*100000+20000+w*1000+t for r in range(3) for w,t in ((1,128),(2,64),(2,128),(4,32),(4,64))]
            files['h12_out.so']=(HERE/'out.so').read_bytes()
            init+="h12out=ct.CDLL(str(Path(__file__).resolve().with_name('h12_out.so')))\nh12out.w2layout.argtypes="+proj+"\nh12out.sumlayout.argtypes=[P]*7+[I,P]\n"
            mix=once(mix,' rc=h12mem.w2x(plan[0]',' rc=h12out.w2layout(plan[0]')
            mix=once(mix,'),6,torch.cuda.current',f'),{a},torch.cuda.current')
            mix=once(mix,' rc=h12sum.sum12_launch(',' rc=h12out.sumlayout(')
            mix=once(mix,'),22128,torch.cuda.current',f'),{b},torch.cuda.current')
        if 'rate' in signals:
            z=signals['rate']
            assert z in [a+10*b+c for a in (100,200) for b in (0,1,2) for c in (range(7) if a==100 else (1,3,6))]
            files['h12_rate.so']=(HERE/'rate.so').read_bytes()
            init+="h12rate=ct.CDLL(str(Path(__file__).resolve().with_name('h12_rate.so')))\nh12rate.w13rate.argtypes="+proj+"\n"
            mix=once(mix,' rc=h12mem.w13x(plan[0]',' rc=h12rate.w13rate(plan[0]')
            mix=once(mix,'),3,torch.cuda.current',f'),{z},torch.cuda.current')
        mix=once(mix,"print('H12 MoE sum W13 W2',(22128, 3, 6),flush=True)",init+f"print('H12 MoE upgrade over 22128/3/6',{signals!r},flush=True)")
        files['mixwrap.py']=mix.encode()
    if 'top' in signals or 'joint' in signals:
        assert (d/CHOICE).read_text().strip()=='exact_1'
        assert digest((d/SITE/'select7_exact.so').read_bytes())=='36d756ac952eb1b33803bdf18fa3b10543cca0caf6969b5e43cdd1bd380b9302'
        files[OPT]=(HERE/'opt.so').read_bytes()
    if 'top' in signals:
        z=signals['top']
        assert z in [w*100+m*10+u for w in (1,4) for m in range(4) for u in (1,8)]
        files[CHOICE]=f'h12_{z}\n'.encode()
    if 'joint' in signals:
        z=signals['joint']
        assert z in [800+m*10+u for m in range(4) for u in (1,8)]
        files[RHELP]=once((HERE/'h12route.py').read_text(),'code=0  # injected',f'code={z}  # injected').encode()
        src=(d/TOP).read_text()
        assert src==(REF/TOP).read_text()
        src=once(src,'    if _installed is None:',"""    from vllm.h12route import produce
    if produce(x,p,ids,src,normalize,pad):
        return True
    if _installed is None:""")
        files[TOP]=src.encode()
        src=(d/'mixed.py').read_text()
        src=once(src,'def joint(l,ids,routes):',"""def joint(l,ids,routes):
 from vllm.h12route import consume
 prepared=consume(l,ids,routes)
 if prepared is not None:return prepared""")
        files['mixed.py']=src.encode()
        src=(d/RUN).read_text()
        i=src.index('            topk_weights, topk_ids = self.router.select_experts(')
        j=src.index('\n\n        if shared_experts_overlapping:',i)
        scope=src[i:j]
        assert scope.count('self.routed_experts.forward_modular(')==1
        src=src[:i]+'            from vllm.h12route import planning\n            with planning(self,router_logits):\n'+indent(scope,'    ')+src[j:]
        files[RUN]=src.encode()
    for path,b in files.items():
        p=d/path
        assert p.resolve()==p and not p.is_symlink() and path in ALLOW
        if path in (RHELP,OPT,'h12_out.so','h12_rate.so'):assert not p.exists()
        if path.endswith('.py'):compile(b,str(p),'exec')
    return files

def apply(d,files,signals):
    ensure(d)
    try:
        base.BKP=BACK
        base.commit(d,files,signals)
    finally:
        base.BKP=BKP

def restore(d,dry=False):
    real(d)
    q=d/BACK;assert not q.is_symlink() and q.resolve()==q
    files=json.loads((q/'manifest.json').read_text())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in ALLOW and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()
    ensure(d)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    for key in ('top','joint','rate','out'):a.add_argument('--'+key,action='store_true')
    a.add_argument('--undo',action='store_true')
    a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:
        restore(d,x.dry_run)
        print('H12 upgrade restored' if not x.dry_run else 'Restore dry-run')
    else:
        signals={key:extra(key) for key in ('top','joint','rate','out') if getattr(x,key)}
        files=generate(d,signals)
        if not x.dry_run:apply(d,files,signals)
        print('H12 upgrade',signals,'dry' if x.dry_run else 'files',len(files))
