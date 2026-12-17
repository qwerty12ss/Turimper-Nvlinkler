"""Install the measured projection choice over the same stopped H12 R5 stack."""
from stage4_install import *
import word_base as W
from gen_words import variants
PERM='.h12-words'
LIB='h12_words.so'
ALLOWED={FUSED,'mixwrap.py',LIB}

def accepted():
    d=HERE/'words-results'
    assert d.resolve()==d
    known=set()
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (HERE/name).resolve().is_relative_to(HERE)
        assert sig==digest((HERE/name).read_bytes()),name
        known.add(name)
    assert {'stage5.py','words.py','replay5.py','words.cu','words.so','words_p.cu','words_p.so','gen_packed.py','wordops.cuh','gen_words.py',
            'word_cases.py','word_bits.py','word_base.py','cache_cpu.py','keep_runtime.py','opt.so',
            'keep8.so','merge.so','combine.so','bench.py'}<=known
    assert {d.name+'/'+f for f in ('r5.json','bits.csv','checks.csv','edge.csv','combined/edge.csv','summary.csv','choice.json')}<=known
    choice=json.loads((d/'choice.json').read_text())
    selected=choice['selected']
    assert selected!='unchanged','no stable gain over R5'
    a=choice['scores'][selected];s=a['overall'];h=a['holdout']
    assert s['pairs']==24 and s['median']>=8 and s['floor']>=-5 and s['positive']>=21 and s['wins']>=s['rounds']*2/3
    assert h['pairs']==18 and h['median']>=8 and h['positive']>=16 and h['wins']>=h['rounds']*2/3
    assert min(a[k]['median'] for k in ('hit','miss'))>=6
    cfg=a['config'];assert cfg['name']==selected
    bits=list(csv.DictReader(open(d/'bits.csv')))
    assert len(bits)==2 and {int(r['gpu']) for r in bits}=={3,4}
    assert all(int(r['pairs'])==65536 and int(r['fields'])==8 and int(r['bitdiff'])==0 for r in bits)
    refs=choice['r5']
    assert refs==json.loads((d/'r5.json').read_text())
    assert refs['merged']==choice['control']['merged'] and refs['grouped']==choice['control']['grouped']
    for fn,n in (('checks.csv',24),('combined/edge.csv' if selected=='best_both' else 'edge.csv',48)):
        rows=[r for r in csv.DictReader(open(d/fn)) if r['variant']==selected]
        assert len(rows)==n and all(int(r['bitdiff'])==0 for r in rows)
        assert {int(r['gpu']) for r in rows}=={3,4}
        if n==24:
            assert {(int(r['archive']),int(r['k'])%100,int(r['gpu'])) for r in rows}=={
                    (k,p,g) for k in (128,256,512) for p in (0,1,2,3) for g in (3,4)}
            assert all(int(r['layers'])==38 for r in rows)
    return dict(cfg,control=refs)

def target(side,key):
    if side==13:
        if key==100:return 'h12merge.merge13_call'
        if key in (110001,110002):return 'h12_pairmix.paired13'
        if 220000<=key<250000:return 'h12_stride13.stride13_call'
    else:
        if key==41610:return 'h12_combine.grouped_call'
        if 110000<=key<120000:return 'h12_pairmix.paired2'
    assert key in {v[0]+delta for v in variants(side) for delta in (0,20000)},(side,key)
    return f'h12_words.word{side}_call'
def prepared5(d,cfg):
    real(d)
    assert not (d/PERM).exists()
    assert cfg['control']==W.config(d)
    assert cfg['mix13']==111 and cfg['mix2']==6 and cfg['sumchoice']==22128
    initial=cfg['control'];m0=initial['merged'];g0=initial['grouped']
    m,g=cfg['merged'],cfg['grouped']
    assert type(m)==type(g)==int
    packed=(m0==110001)
    if packed:
        assert (m==m0 or 330000<=m<340000) and (g==g0 or 340000<=g<350000)
    else:assert m not in (110001,110002) and m<330000 and g<330000
    if m0==110002:assert g!=g0 and (m==100 or g==41610 or (m>=310000 and g>=320000))
    else:assert (m==m0 or m>=310000) and (g==g0 or g>=320000)
    assert m>=310000 or g>=320000
    text=(d/'mixwrap.py').read_text()
    init="h12_words=ct.CDLL(str(Path(__file__).resolve().with_name('h12_words.so')))\n"
    for side,prior,key,suffix in ((13,m0,m,',None,None,'),(2,g0,g,'),None,')):
        old,new=target(side,prior),target(side,key)
        if old==new:continue
        text=once(text,' rc='+old+'(',' rc='+new+'(')
        text=once(text,suffix+str(prior)+',torch.cuda.current',suffix+str(key)+',torch.cuda.current')
        if new.startswith('h12_words.'):init+=new+'.argtypes=[P]*3+[I]+[P]*9+[I,P]\n'
    text=once(text,'def prepare(ids,fmt):',init+'def prepare(ids,fmt):')
    prev='H12 active '
    if m0!=100 or g0!=41610:prev+=('pairmix ' if g0!=41610 else 'stride13 ')
    prev+=f'merged={m0} W2=6 grouped={g0} K7'
    f=once((d/FUSED).read_text(),prev,f'H12 active words merged={m} W2=6 grouped={g} K7')
    out={LIB:(HERE/('words_p.so' if packed else 'words.so')).read_bytes(),FUSED:f.encode(),'mixwrap.py':text.encode()}
    for name,b in out.items():
        p=d/name
        assert p.resolve()==p and not p.is_symlink() and p.parent.resolve().is_relative_to(d)
        if name.endswith('.py'):compile(b,name,'exec')
        else:assert not p.exists()
    return out
def save5(d,files,cfg):
    try:
        base.BKP=PERM
        base.commit(d,files,cfg)
    finally:base.BKP=BKP
def undo5(d,dry=False):
    real(d)
    q=d/PERM;assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_bytes())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in ALLOWED and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    assert set(saved)==ALLOWED
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:undo5(d,x.dry_run);print('H12 words restored',x.dry_run)
    else:
        cfg=accepted();files=prepared5(d,cfg)
        if not x.dry_run:save5(d,files,cfg)
        print('H12 words',cfg,'dry' if x.dry_run else 'installed')
