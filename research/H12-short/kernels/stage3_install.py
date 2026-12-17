"""Apply a single verified complete-path candidate to a stopped H12 clone after merge_install.py."""
from merge_install import *
SLOT='.h12-selected'
ALLOW3=(FUSED,'mixwrap.py','h12_shape.so','h12_narrow.so','h12_combine.so')
def selected(stage):
    d=HERE/(stage+'-results')
    files=set()
    for filename in ('inputs.sha256','pass.sha256'):
        for line in (d/filename).read_text().splitlines():
            sig,name=line.split()
            assert (HERE/name).resolve().is_relative_to(HERE)
            assert sig==digest((HERE/name).read_bytes()),name
            files.add(name)
    assert {'campaign.py','merge.so','narrow.so','rate.so','mem.so','sum.so','bench.py','stage3.py',stage+'.py'}<=files
    if stage!='recheck':assert stage+'.so' in files
    table=json.loads((d/'choice.json').read_text())
    name=table['selected']
    assert name!='unchanged',stage+' has no verified winner'
    assert table['baseline']==dict(name='H11K',mix13=111,mix2=6,sumchoice=22128,merged=100,grouped=0)
    item=table['scores'][name]
    assert item['median']>=8 and item['positive']>=15 and item['floor']>=-5 and item['wins']>=156
    assert item['holdout_median']>=8 and item['holdout_positive']>=10 and item['holdout_wins']>=104
    for fn,n in (('checks.csv',18),('edge.csv',48)):
        if name=='best_both' and fn=='edge.csv':fn='combo/edge.csv'
        rows=[r for r in csv.DictReader(open(d/fn)) if r['variant']==name]
        assert len(rows)==n and all(int(r['bitdiff'])==0 for r in rows)
        assert {int(r['gpu']) for r in rows}=={3,4}
    cfg=item['config'];assert cfg['name']==name
    return cfg
def prepared(d,cfg):
    real(d)
    m=d/MERGE/'manifest.json'
    assert m.resolve()==m and not (d/SLOT).exists()
    manifest=json.loads(m.read_bytes())
    assert manifest['choice']=={'merged':100}
    for r in manifest['files']:
        p=d/r['path'];assert p.resolve()==p and digest(p.read_bytes())==r['after']
    assert cfg['mix13']==111 and cfg['sumchoice']==22128
    new={}
    f=(d/FUSED).read_text();s=(d/'mixwrap.py').read_text()
    init=''
    def add(stem):
        nonlocal init
        lib='h12_'+stem
        file=lib+'.so'
        if file not in new:
            new[file]=(HERE/(stem+'.so')).read_bytes()
            init+=f"{lib}=ct.CDLL(str(Path(__file__).resolve().with_name({file!r})))\n"
        return lib
    mm,down,g=cfg['merged'],cfg['mix2'],cfg['grouped']
    assert all(type(a)==int for a in (mm,down,g))
    if mm!=100:
        assert mm>=1000000
        lib=add('shape')
        init+=f'{lib}.scheduled13.argtypes=[P]*3+[I]+[P]*9+[I,P]\n'
        s=once(s,' rc=h12merge.merge13_call(',f' rc={lib}.scheduled13(')
        s=once(s,',None,None,100,torch.cuda.current',f',None,None,{mm},torch.cuda.current')
    if g:
        assert down==6 and mm==100
        lib=add('combine')
        init+=f'{lib}.grouped_call.argtypes=[P]*3+[I]+[P]*9+[I,P]\n'
        f=once(f,'            y=x.new_empty((64,2048))\n','')
        f=once(f,'            mixwrap.down(plan,slots,offset,act,w2,self.quant_config.w2_scale,weights,custom[1],y,21)\n            mixwrap.combine(custom[0],emap,custom[1],y,output,logical,plan[1])',
               '            mixwrap.down(plan,slots,offset,act,w2,self.quant_config.w2_scale,weights,custom[1],output,21)')
        s=once(s,' and out.numel()==131072',' and out.shape==(8,2048)')
        s=once(s,' rc=h12mem.w2x(plan[0]',f' rc={lib}.grouped_call(plan[0]')
        s=once(s,'),6,torch.cuda.current',f'),None,{g},torch.cuda.current')
    elif down!=6:
        if down>=20000:
            mode='shape' if down>=1000000 else 'narrow'
            lib=add(mode)
            function='scheduled2' if mode=='shape' else 'w2x'
            init+=f'{lib}.{function}.argtypes=[P]*3+[I]+[P]*8+[I,P]\n'
            s=once(s,' rc=h12mem.w2x(plan[0]',f' rc={lib}.{function}(plan[0]')
        else:assert down in (1,2,3,4,5,9)
        s=once(s,'),6,torch.cuda.current',f'),{down},torch.cuda.current')
    assert (mm,down,g)!=(100,6,0)
    f=once(f,'H12 W13 fused SiLU 100 W2 8x128 K7',f'H12 active merged={mm} W2={down} grouped={g} K7')
    s=once(s,'def prepare(ids,fmt):',init+'def prepare(ids,fmt):')
    new[FUSED]=f.encode();new['mixwrap.py']=s.encode()
    for path,b in new.items():
        p=d/path
        assert p.resolve()==p and not p.is_symlink() and path in ALLOW3
        if path.endswith('.py'):compile(b,path,'exec')
        else:assert not p.exists()
    return new
def save3(d,files,cfg):
    try:
        base.BKP=SLOT
        base.commit(d,files,cfg)
    finally:base.BKP=BKP
def undo3(d,dry=False):
    real(d)
    q=d/SLOT;assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_text())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in ALLOW3 and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--stage',choices=('shape','recheck','combine'))
    a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:undo3(d,x.dry_run);print('H12 selection restored',x.dry_run)
    else:
        assert x.stage
        cfg=selected(x.stage);files=prepared(d,cfg)
        if not x.dry_run:save3(d,files,cfg)
        print('H12 verified setting',cfg,'dry' if x.dry_run else 'installed')
