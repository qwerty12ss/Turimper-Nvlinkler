"""Private, local TP2 lab from a stopped, checksum-verified source tree."""
from pathlib import Path
import tempfile,hashlib,os,shutil,json,secrets
from prepare import PINNED
assert __debug__
os.umask(0o077)
B,X=[Path(os.environ[name]).resolve(strict=True) for name in ['B','X']]
U=B/'live'
Z=X.parent/'tp2-H17-prefill-1216'
reports=Path(os.environ['E']).parent/'reports'
prior=reports/'H17-draft'
def patch(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
def script(name,source):
    compile(source,str(name),'exec');name.write_text(source)
def stage():
    assert (X/'STOP').is_file() and not Z.exists() and not U.exists()
    assert not (X/'state/key').exists() and (B/'candidate/pp17_scan.so').is_file()
    for name,digest in PINNED.items():assert hashlib.sha256((X/name).read_bytes()).hexdigest()==digest
    U.mkdir(mode=0o700)
    for name,digest in [('collect.py','1c69a15a481cff297311a229f434afde332780ad714ef3b336ab9708abafa791'),('kl.py','a412e4279f52fcb283065882105cc64ec92eeb264aa4ff218c7e3abaeb498bfb')]:
        assert hashlib.sha256((prior/name).read_bytes()).hexdigest()==digest
    raw=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='prefill17-results-'))
    (U/'root').write_text(str(raw));(U/'trace-path').write_text(str(raw))
    s=(prior/'collect.py').read_text()
    s=patch(s,"assert E.name=='tp2-H15-audit-1216'","assert E.name=='tp2-H17-prefill-1216'")
    s=patch(s,'127.0.0.1:18759','127.0.0.1:18767')
    s=patch(s,"    if kind.startswith('live'):cfg['variant17']=kind[4]","    cfg.update(variant17=3,prefill17=int(os.environ['PP_MODE']))")
    s=patch(s,"            row['encoder14']=","            row['pp17']=re.findall(r'PP17 routes (\\d+) (\\d+) (\\d+) (\\d+) (\\d+)',log)\n            row['encoder14']=")
    script(U/'collect.py',s)
    for name in ['tasks17.py','kl.py']:shutil.copyfile(prior/name,U/name)
    def ignore(path,names):
        if Path(path)==X:
            return [x for x in names if x in ('state','engine.log','profile15') or x.endswith(('.pstats','.jsonl','.log'))]
        return [x for x in names if x=='__pycache__']
    shutil.copytree(X,Z,symlinks=True,ignore=ignore)
    assert (Z/'STOP').is_file() and (X/'STOP').is_file()
    (Z/'state').mkdir(mode=0o700)
    for f in (B/'candidate').rglob('*'):
        if not f.is_file():continue
        dst=Z/f.relative_to(B/'candidate')
        assert not dst.is_symlink() and dst.resolve().is_relative_to(Z)
        shutil.copyfile(f,dst)
    (Z/'runtime').write_text(str(Z/'.build')+'\n')
    script(Z/'serve.py',patch((Z/'serve.py').read_text(),'state, 18759,','state, 18767,'))
    # Observe actual routing only on the separate accuracy pass.
    s=(Z/'pp17.py').read_text()
    s=patch(s,'def begin(cfg):','''_hits = None
def begin(cfg):
    global _hits
    _hits = [0,0,0] if cfg.get("audit") else None''')
    s=patch(s,'    global _mode\n    _mode = 0','''    global _mode, _hits
    if _hits is not None:
        print("PP17 routes",torch.cuda.current_device(),_mode,*_hits,flush=True)
    _hits = None
    _mode = 0''')
    s=patch(s,'    code = function(','''    if _hits is not None:
        _hits[0 if function is _scan else 1 if function is _dense else 2] += 1
    code = function(''')
    script(Z/'pp17.py',s)
    (Z/'state/h14-signing-key').write_bytes(secrets.token_bytes(32))
    (Z/'active7.json').write_text(json.dumps(dict(mode='L',meter=False,audit=False)))
    for k,v in {'draft_mode':'3','draft_diag':'0','which6':'V','job':'h14-init','policy12':'138','audit_path':'','state/mode':'B'}.items():
        assert not (Z/k).is_symlink()
        (Z/k).write_text(v)
    print('Staged, stopped',Z)
if __name__=='__main__':stage()
