"""Install one verified stage-4 change over a stopped H12 clone. No GPU initialisation.
Can combine keep8 with at most one projection change, in either order. Undo individually.
"""
from stage3_install import *
from keep_runtime import RUNTIME_SHA
CACHE='rev2/cache_pool.py'
KSO=SITE+'h12_keep.so'
KAPI=SITE+'keep_runtime.py'
ALLOW4={'keep8':{KSO,KAPI,RHELP,CACHE,'mixed.py'},
        'pairmix':{FUSED,'mixwrap.py','h12_pairmix.so'},
        'stride13':{FUSED,'mixwrap.py','h12_stride13.so'}}
def backup(stage):return '.h12-'+stage
def validated(stage):
    d=HERE/(stage+'-results')
    assert stage in ALLOW4 and d.resolve()==d
    files=set()
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (HERE/name).resolve().is_relative_to(HERE)
        assert sig==digest((HERE/name).read_bytes()),name
        files.add(name)
    assert {'stage4.py','campaign4.py','campaign.py','bench.py','combine.so','merge.so',stage+'.so',stage+'.py',stage+'.cu',
            d.name+'/choice.json',d.name+'/checks.csv',d.name+'/summary.csv',d.name+'/raw.csv'}<=files
    table=json.loads((d/'choice.json').read_text())
    if stage=='keep8':
        assert {'cache_cpu.py','keep_runtime.py','opt.so','opt.cu',d.name+'/cases.csv'}<=files
        assert table['runtime']==RUNTIME_SHA and table['binary_sha']==digest((HERE/'keep8.so').read_bytes())
        assert table['source_sha']==digest((HERE/'keep8.cu').read_bytes())
        mode=table['mode'];assert type(mode)==int and 1<=mode<=8,'no verified keep8 variant'
        key='keep'+str(mode)
        s=table['screen'][key];u=table['sequence'][key]
        assert table['peak'][key]['median_us']>=-100
        assert s['hit']['median_us']>0 and min(x['median_us'] for x in s.values())>=-18
        assert u['pairs']==12 and u['median_us']>=6 and u['min_us']>=-4 and u['positive']>=11 and u['wins']>=.78*u['trials']
        rows=list(csv.DictReader(open(d/'checks.csv')))
        assert len(rows)==6 and {(int(r['k']),int(r['gpu'])) for r in rows}=={(k,g) for k in (128,256,512) for g in (3,4)}
        for r in rows:
            assert int(r['edge_cases'])>=13 and int(r['modes'])==8 and int(r['layers'])==7296 and int(r['misses'])>0
            assert all(int(r[k])==0 for k in ('id_diff','logical_diff','probability_bitdiff','route_bitdiff',
                                               'metadata_bitdiff','weight_and_scale_bitdiff'))
        return dict(stage=stage,mode=mode)
    assert {d.name+'/edge.csv',d.name+'/screen-checks.csv',d.name+'/inputs.sha256'}<=files
    cfg=selected('combine')
    assert dict(cfg,name='H11K')==table['baseline'] and cfg['merged']==100 and cfg['grouped']==41610
    key=table['selected'];assert key!='unchanged',stage+' has no verified winner'
    a=table['scores'][key]
    assert a['median']>=8 and a['positive']>=15 and a['floor']>=-5 and a['wins']>=156
    assert a['holdout_median']>=8 and a['holdout_positive']>=10 and a['holdout_wins']>=104
    for fn,n in (('checks.csv',18),('edge.csv',48),('screen-checks.csv',6)):
        rows=[r for r in csv.DictReader(open(d/fn)) if r['variant']==key]
        assert len(rows)==n and all(int(r['bitdiff'])==0 for r in rows)
        assert {int(r['gpu']) for r in rows}=={3,4}
    c=a['config'];assert c['name']==key
    return dict(c,stage=stage)
def before(d,which,names):
    m=d/which/'manifest.json'
    assert m.resolve()==m
    v=json.loads(m.read_text())
    rows={r['path']:r for r in v['files']}
    for name in names:
        f=d/name
        assert f.resolve()==f and digest(f.read_bytes())==rows[name]['after'],name
    return v['choice']

def projections(d,cfg):
    stage=cfg['stage']
    assert stage in ('pairmix','stride13')
    assert not any((d/backup(k)).exists() for k in ('pairmix','stride13'))
    assert before(d,SLOT,[FUSED,'mixwrap.py','h12_combine.so'])==selected('combine')
    assert (cfg['mix13'],cfg['mix2'],cfg['sumchoice'])==(111,6,22128)
    mm,g=cfg['merged'],cfg['grouped']
    assert type(mm)==type(g)==int
    if stage=='pairmix':
        from gen_pairmix import variants
        assert (mm,g) in {(110000+p if p else 100,k) for k,p,*_ in variants()}
    else:
        from gen_stride13 import variants
        assert g==41610 and mm in {k for k,*_ in variants()}
    f=(d/FUSED).read_text();s=(d/'mixwrap.py').read_text()
    lib='h12_'+stage
    file=lib+'.so'
    init=f"{lib}=ct.CDLL(str(Path(__file__).resolve().with_name({file!r})))\n"
    if mm!=100:
        fn='paired13' if stage=='pairmix' else 'stride13_call'
        init+=f'{lib}.{fn}.argtypes=[P]*3+[I]+[P]*9+[I,P]\n'
        s=once(s,' rc=h12merge.merge13_call(',f' rc={lib}.{fn}(')
        s=once(s,',None,None,100,torch.cuda.current',f',None,None,{mm},torch.cuda.current')
    if g!=41610:
        init+=f'{lib}.paired2.argtypes=[P]*3+[I]+[P]*9+[I,P]\n'
        s=once(s,' rc=h12_combine.grouped_call(',f' rc={lib}.paired2(')
        s=once(s,'),None,41610,torch.cuda.current',f'),None,{g},torch.cuda.current')
    f=once(f,'H12 active merged=100 W2=6 grouped=41610 K7',f'H12 active {stage} merged={mm} W2=6 grouped={g} K7')
    s=once(s,'def prepare(ids,fmt):',init+'def prepare(ids,fmt):')
    return {FUSED:f.encode(),'mixwrap.py':s.encode(),file:(HERE/(stage+'.so')).read_bytes()}

def keep(d,cfg):
    assert cfg['stage']=='keep8' and cfg['mode'] in range(1,9)
    assert before(d,BACK,[RHELP,'mixed.py',TOP,OPT,RUN])['joint']==838
    assert (d/OPT).read_bytes()==(HERE/'opt.so').read_bytes()
    assert (d/CACHE).read_bytes()==(REF/CACHE).read_bytes()
    assert digest((Path((d/'runtime').read_text().strip())/'libstage.so').read_bytes())==RUNTIME_SHA
    code=(d/RHELP).read_text()
    code=once(code,'ctx=[layer,None] if','ctx=[layer,None,None] if')
    code=once(code,'if ctx is not None and ctx[1] is not None:',
              'if ctx is not None and (ctx[1] is not None or ctx[2] is not None):')
    code=once(code,'_api=None',"""_api=None
_pool=None
_cache_layers=set()
_keep_mode="""+str(cfg['mode'])+"""

def initialize_fill(pool):
    global _api,_pool
    from vllm.keep_runtime import Keep
    assert _api is None and _pool is None and not torch.cuda.is_current_stream_capturing()
    assert pool.helper is None
    api=Keep(Path(__file__).with_name('h12_keep.so'),pool.lib)
    api.pool(pool)
    _api,_pool=api,pool
    print('H12 fused LRU bound',_keep_mode,'38/38 layers',flush=True)

def finish_cache(pool,l,logical,mapped):
    ctx=_active.get()
    if ctx is None or ctx[2] is None:return False
    assert ctx[1] is None and pool is _pool and not pool.hot.live
    stream=torch.cuda.current_stream().cuda_stream
    assert ctx[2]==(l,logical.data_ptr(),mapped.data_ptr(),stream)
    if _keep_mode<=2:
        rc=_api.fill(l,stream)
        if rc!=0:raise RuntimeError(('H12 LRU native fill',l,rc))
    ctx[2]=None
    _cache_layers.add(l)
    if len(_cache_layers)==38 and not getattr(finish_cache,'reported',False):
        finish_cache.reported=True
        print('H12 fused LRU active',_keep_mode,'38/38 layers',flush=True)
    return True
""")
    start=code.index('    if _api is None:')
    last=code.index('    l=ctx[0]',start)
    code=code[:start]+'''    assert _api is not None and routes.pool is _pool and ctx[2] is None
'''+code[last:]
    code=once(code,'    rc=_api(x.data_ptr()',"""    mapped=routes.pool.mapped[l]
    assert mapped.device==logical.device and mapped.dtype==torch.int32 and mapped.is_contiguous()
    rc=_api.call(x.data_ptr()""")
    code=once(code,'backup,code,stream)','backup,l,mapped.data_ptr(),_keep_mode,stream)')
    code=once(code,'    ctx[1]=(ids,logical,(tasks,count),stream,tracing)',
              '    ctx[1]=(ids,logical,(tasks,count),stream,tracing)\n    ctx[2]=(l,logical.data_ptr(),mapped.data_ptr(),stream)')
    mixed=once((d/'mixed.py').read_text()," print('MIXED_PACK',",
              " from vllm.h12route import initialize_fill\n initialize_fill(p)\n print('MIXED_PACK',")
    pool=once((d/CACHE).read_text(),'  check(self.lib.apply_cache(','''  if prepared and 1<=l<=38:
   from vllm.h12route import finish_cache
   if finish_cache(self,l,safe,out):return (l,*self.gemm[l])
  check(self.lib.apply_cache(''')
    return {KSO:(HERE/'keep8.so').read_bytes(),KAPI:(HERE/'keep_runtime.py').read_bytes(),
            RHELP:code.encode(),'mixed.py':mixed.encode(),CACHE:pool.encode()}

def prepared4(d,cfg):
    real(d)
    stage=cfg['stage']
    assert not (d/backup(stage)).exists()
    files=keep(d,cfg) if stage=='keep8' else projections(d,cfg)
    assert set(files)==ALLOW4[stage]
    for name,data in files.items():
        p=d/name
        assert p.resolve()==p and not p.is_symlink() and p.parent.resolve().is_relative_to(d)
        if name.endswith('.py'):compile(data,name,'exec')
        if name.endswith('.so') or name==KAPI:assert not p.exists()
    return files

def save4(d,files,cfg):
    try:
        base.BKP=backup(cfg['stage'])
        base.commit(d,files,cfg)
    finally:base.BKP=BKP

def undo4(d,stage,dry=False):
    real(d)
    q=d/backup(stage);assert q.resolve()==q
    files=json.loads((q/'manifest.json').read_text())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in ALLOW4[stage] and p.resolve()==p and digest(p.read_bytes())==r['after']
        source=(q/str(i)).read_bytes() if r['before'] else None
        if source is not None:assert digest(source)==r['before']
        saved[name]=source
    assert set(saved)==ALLOW4[stage]
    if dry:return
    for name,b in reversed(list(saved.items())):real(d);place(d/name,b)
    for i,_ in enumerate(files):(q/str(i)).unlink(missing_ok=True)
    (q/'manifest.json').unlink();q.rmdir()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    a.add_argument('--stage',choices=tuple(ALLOW4),required=True)
    a.add_argument('--undo',action='store_true');a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:undo4(d,x.stage,x.dry_run);print('H12 stage restored',x.stage,x.dry_run)
    else:
        cfg=validated(x.stage);files=prepared4(d,cfg)
        if not x.dry_run:save4(d,files,cfg)
        print('H12 verified setting',cfg,'dry' if x.dry_run else 'installed')
