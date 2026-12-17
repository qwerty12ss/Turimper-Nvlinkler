"""Install the selected slot 7 W2 layout above the measured slot 6 choice."""
from active_install import *
import control7
from gen_bank2 import variants as modes2
BANK='.h12-bank2'
LIB2='h12_bank2.so'
FILES2={LIB2,FUSED,'mixwrap.py'}

def accepted2():
    d=HERE/'bank2-results'
    assert d.resolve()==d
    known=set()
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (HERE/name).resolve().is_relative_to(HERE)
        assert sig==digest((HERE/name).read_bytes()),name
        known.add(name)
    assert {'stage7.py','bank2.py','bank2.so','bank2.cu','gen_bank2.py','control7.py',
            'bank_cases.py','wordops.cuh','replay5.py','cache_cpu.py','keep_runtime.py','opt.so',
            'keep8.so','merge.so','pairmix.so','bench.py','words_p.so','stripes_p.so','stage5_install.py',
            'stripe_install.py','check_bank2.py','build_bank2.sh'}<=known
    assert {d.name+'/'+f for f in ('r5.json','bits.csv','checks.csv','edge.csv','summary.csv','choice.json','cases.csv')}<=known
    data=json.loads((d/'choice.json').read_text())
    key=data['selected'];assert key!='unchanged','no stable gain from W2 layout'
    a=data['scores'][key];s=a['overall'];h=a['holdout']
    assert s['pairs']==24 and s['median']>=8 and s['floor']>=-5 and s['positive']>=21 and s['wins']>=s['rounds']*2/3
    assert h['pairs']==18 and h['median']>=8 and h['positive']>=16 and h['wins']>=h['rounds']*2/3
    assert min(a[k]['median'] for k in ('hit','miss'))>=6
    refs=data['r5'];assert refs==json.loads((d/'r5.json').read_text())==W.config()
    control=data['control'];assert control==control7.prior()
    cfg=a['config'];assert cfg['name']==key
    assert cfg['merged']==control['merged']
    for fn,n in (('checks.csv',24),('edge.csv',48),('screen-checks.csv',6)):
        assert d.name+'/'+fn in known
        rows=[r for r in csv.DictReader(open(d/fn)) if r['variant']==key]
        assert len(rows)==n and all(int(r['bitdiff'])==0 for r in rows)
        assert {int(r['gpu']) for r in rows}=={3,4}
        if n!=48:assert all(int(r['layers'])==38 and int(r['graph_bitdiff'])==0 for r in rows)
        if n==24:
            assert {(int(r['archive']),int(r['k'])%100,int(r['gpu'])) for r in rows}=={
                    (k,p,g) for k in (128,256,512) for p in (0,1,2,3) for g in (3,4)}
    return dict(cfg,control=control)


def files2(d,cfg):
    real(d)
    assert not (d/BANK).exists()
    assert cfg['mix13']==111 and cfg['mix2']==6 and cfg['sumchoice']==22128
    initial=cfg['control'];m0=initial['merged'];g0=initial['grouped'];stage=initial['stage']
    m,g=cfg['merged'],cfg['grouped']
    assert type(m)==type(g)==int and g in {k for k,*_ in modes2()} and m==m0
    assert before(d,backup('keep8'),ALLOW4['keep8'])==validated('keep8')
    if stage=='pairmix':
        assert not (d/PERM).exists() and not (d/STRIPE).exists()
        prev=W.config(d)
    elif stage=='words':
        assert not (d/STRIPE).exists()
        prev=before(d,PERM,ALLOWED);assert prev==accepted()
    elif stage=='stripes':
        assert not (d/PERM).exists()
        names=(ALLOWED-{LIB})|{STRIPELIB}
        if g0!=111182:names.add(LIB)
        prev=before(d,STRIPE,names);assert prev==winner()
    elif stage=='active13':
        prev=before(d,ACTIVE,FILES13);assert prev==accepted13()
    else:raise ValueError(stage)
    assert (prev['merged'],prev['grouped'])==(m0,g0)
    old=target(2,g0)
    text=(d/'mixwrap.py').read_text()
    out={LIB2:(HERE/'bank2.so').read_bytes()}
    init="h12_bank2=ct.CDLL(str(Path(__file__).resolve().with_name('h12_bank2.so')))\nh12_bank2.bank2_call.argtypes=[P]*3+[I]+[P]*9+[I,P]\n"
    init+=f"assert h12_bank2.bank2_control()=={g0}\n"
    text=once(text,' rc='+old+'(',' rc=h12_bank2.bank2_call(')
    text=once(text,'),None,'+str(g0)+',torch.cuda.current','),None,'+str(g)+',torch.cuda.current')
    text=once(text,'def prepare(ids,fmt):',init+'def prepare(ids,fmt):')
    prev=f'H12 active {stage} merged={m0} W2=6 grouped={g0} K7'
    f=once((d/FUSED).read_text(),prev,f'H12 active bank2 merged={m} W2=6 grouped={g} K7')
    out[FUSED]=f.encode();out['mixwrap.py']=text.encode()
    for name,b in out.items():
        p=d/name
        assert p.resolve()==p and not p.is_symlink() and p.parent.resolve().is_relative_to(d)
        if name.endswith('.py'):compile(b,name,'exec')
        else:assert not p.exists()
    return out

def store2(d,files,cfg):
    try:
        base.BKP=BANK
        base.commit(d,files,cfg)
    finally:base.BKP=BKP

def undo2(d,dry=False):
    real(d)
    q=d/BANK;assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_bytes())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in FILES2 and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    assert set(saved)==FILES2
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:undo2(d,x.dry_run);print('H12 bank2 restored',x.dry_run)
    else:
        cfg=accepted2();files=files2(d,cfg)
        if not x.dry_run:store2(d,files,cfg)
        print('H12 bank2',cfg,'dry' if x.dry_run else 'installed')
