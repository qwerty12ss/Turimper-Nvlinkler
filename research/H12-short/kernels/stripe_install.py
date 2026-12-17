"""Install the measured coalesced W13 and its measured W2 over a stopped R5-equivalent clone."""
from stage5_install import *
from gen_stripes import variants as stripe_variants
STRIPE='.h12-stripes'
STRIPELIB='h12_stripes.so'
def winner():
    d=HERE/'stripes-results'
    assert d.resolve()==d
    known=set()
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (HERE/name).resolve().is_relative_to(HERE)
        assert sig==digest((HERE/name).read_bytes()),name
        known.add(name)
    assert {'stage5.py','stripes.py','replay5.py','stripes.cu','stripes.so','stripes_p.so','stripes_p.cu','words_p.so','wordops.cuh','gen_stripes.py',
            'word_cases.py','word_bits.py','word_base.py','cache_cpu.py','keep_runtime.py','opt.so',
            'keep8.so','merge.so','combine.so','bench.py','words.so','words-results/pass.sha256',
            'words-results/choice.json','stage5_install.py'}<=known
    assert {d.name+'/'+f for f in ('r5.json','bits.csv','checks.csv','edge.csv','summary.csv','choice.json')}<=known
    data=json.loads((d/'choice.json').read_text())
    key=data['selected'];assert key!='unchanged','no stable gain from stripes'
    a=data['scores'][key]
    def guard(report):
        s=report['overall'];h=report['holdout']
        assert s['pairs']==24 and s['median']>=8 and s['floor']>=-5 and s['positive']>=21 and s['wins']>=s['rounds']*2/3
        assert h['pairs']==18 and h['median']>=8 and h['positive']>=16 and h['wins']>=h['rounds']*2/3
        assert min(report[k]['median'] for k in ('hit','miss'))>=6
    guard(a)
    refs=data['r5'];assert refs==json.loads((d/'r5.json').read_text())
    assert data['prior']==json.loads((HERE/'words-results/choice.json').read_text())['selected']
    previous=refs
    if data['prior']!='unchanged':
        previous=accepted()
        assert previous['control']==refs
        assert data['direct']['config']==a['config']
        guard(data['direct'])
    assert (previous['merged'],previous['grouped'])==(data['control']['merged'],data['control']['grouped'])
    cfg=a['config'];assert cfg['name']==key
    assert cfg['grouped']==(41610 if previous['merged']==110002 else previous['grouped'])
    bits=list(csv.DictReader(open(d/'bits.csv')))
    assert len(bits)==2 and {int(r['gpu']) for r in bits}=={3,4}
    assert all(int(r['pairs'])==65536 and int(r['fields'])==8 and int(r['bitdiff'])==0 for r in bits)
    files=[('checks.csv',24),('edge.csv',48),('screen-checks.csv',6)]
    if data['prior']!='unchanged':files.append(('direct/checks.csv',24))
    for fn,n in files:
        assert d.name+'/'+fn in known
        rows=[r for r in csv.DictReader(open(d/fn)) if r['variant']==key]
        assert len(rows)==n and all(int(r['bitdiff'])==0 for r in rows)
        assert {int(r['gpu']) for r in rows}=={3,4}
        if n==24:
            assert {(int(r['archive']),int(r['k'])%100,int(r['gpu'])) for r in rows}=={
                    (k,p,g) for k in (128,256,512) for p in (0,1,2,3) for g in (3,4)}
            assert all(int(r['layers'])==38 for r in rows)
    return dict(cfg,control=refs)

def stripe_files(d,cfg):
    real(d)
    assert not (d/STRIPE).exists() and not (d/PERM).exists()
    assert cfg['control']==W.config(d)
    assert cfg['mix13']==111 and cfg['mix2']==6 and cfg['sumchoice']==22128
    initial=cfg['control'];m0=initial['merged'];g0=initial['grouped']
    m,g=cfg['merged'],cfg['grouped']
    packed=(m0==110001)
    assert type(m)==type(g)==int and m in {k+(50000 if packed else 0) for k,*_ in stripe_variants()}
    assert g==(41610 if m0==110002 else g0) or g in {k+(20000 if packed else 0) for k,*_ in variants(2)}
    text=(d/'mixwrap.py').read_text()
    out={STRIPELIB:(HERE/('stripes_p.so' if packed else 'stripes.so')).read_bytes()}
    init="h12_stripes=ct.CDLL(str(Path(__file__).resolve().with_name('h12_stripes.so')))\nh12_stripes.stripe13_call.argtypes=[P]*3+[I]+[P]*9+[I,P]\n"
    text=once(text,' rc='+target(13,m0)+'(',' rc=h12_stripes.stripe13_call(')
    text=once(text,',None,None,'+str(m0)+',torch.cuda.current',',None,None,'+str(m)+',torch.cuda.current')
    if g!=g0:
        new=target(2,g)
        text=once(text,' rc='+target(2,g0)+'(',' rc='+new+'(')
        text=once(text,'),None,'+str(g0)+',torch.cuda.current','),None,'+str(g)+',torch.cuda.current')
        if new.startswith('h12_words.'):
            init+="h12_words=ct.CDLL(str(Path(__file__).resolve().with_name('h12_words.so')))\nh12_words.word2_call.argtypes=[P]*3+[I]+[P]*9+[I,P]\n"
            out[LIB]=(HERE/('words_p.so' if packed else 'words.so')).read_bytes()
    text=once(text,'def prepare(ids,fmt):',init+'def prepare(ids,fmt):')
    prev='H12 active '
    if m0!=100 or g0!=41610:prev+=('pairmix ' if g0!=41610 else 'stride13 ')
    prev+=f'merged={m0} W2=6 grouped={g0} K7'
    f=once((d/FUSED).read_text(),prev,f'H12 active stripes merged={m} W2=6 grouped={g} K7')
    out[FUSED]=f.encode();out['mixwrap.py']=text.encode()
    for name,b in out.items():
        p=d/name
        assert p.resolve()==p and not p.is_symlink() and p.parent.resolve().is_relative_to(d)
        if name.endswith('.py'):compile(b,name,'exec')
        else:assert not p.exists()
    return out
def store_stripe(d,files,cfg):
    try:
        base.BKP=STRIPE
        base.commit(d,files,cfg)
    finally:base.BKP=BKP
def revert_stripe(d,dry=False):
    real(d)
    q=d/STRIPE;assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_bytes())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in ALLOWED|{STRIPELIB} and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    assert set(saved) in (ALLOWED|{STRIPELIB},(ALLOWED-{LIB})|{STRIPELIB})
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:revert_stripe(d,x.dry_run);print('H12 stripes restored',x.dry_run)
    else:
        cfg=winner();files=stripe_files(d,cfg)
        if not x.dry_run:store_stripe(d,files,cfg)
        print('H12 stripes',cfg,'dry' if x.dry_run else 'installed')
