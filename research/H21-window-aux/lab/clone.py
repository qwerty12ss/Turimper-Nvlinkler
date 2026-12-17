from pathlib import Path
import shutil,os,sys,ast
f,r,a,x,n=[Path(os.environ[j]).resolve() for j in ('F','R','A','X','N')]
assert a.name=='tp2-window21-aux-1217' and not a.exists() and all((z/'STOP').exists() for z in [x,n])
assert not (n/'state/key').exists() and not (n/'state/h14-signing-key').exists()
def ignore(p,names):
 if Path(p)==n:return [z for z in names if z in ('engine.log','state') or z.endswith('.jsonl')]
 return ['__pycache__']
shutil.copytree(n,a,symlinks=True,ignore=ignore)
(a/'state').mkdir(mode=0o700)
for rel in ['lab.sh','gate.py','graph14.py','qsa10.py','serve.py','.build/site/vllm/models/qwen4_exp/nvidia/model.py']:
 assert (a/rel).resolve().is_relative_to(a)
 shutil.copyfile(x/rel,a/rel)
def sub(p,ops):
 assert p.resolve().is_relative_to(a) or p.resolve().is_relative_to(f)
 s=p.read_text()
 for old,new in ops:
    assert s.count(old)==1,(p,old,s.count(old))
    s=s.replace(old,new)
 if p.suffix=='.py':compile(s,str(p),'exec')
 p.write_text(s)
sub(a/'serve.py',[('18776','18817')])
d=a/'.build/site/vllm'
shutil.copyfile(f/'src/route.so',d/'keep21.so')
sub(d/'h12route.py',[
 ('    _api,_pool=api,pool','''    global ms_api
    ms_api=Keep(Path(__file__).with_name('keep21.so'),pool.lib)
    ms_api.pool(pool)
    _api,_pool=api,pool'''),
 ('    rc=_api.call(x.data_ptr()',"""    import window18
    use_ms=window18.arm in ('U','V') and torch.cuda.is_current_stream_capturing()
    if use_ms:window18.count['route21']+=1
    rc=(ms_api if use_ms else _api).call(x.data_ptr()"""),
 ('mapped.data_ptr(),_keep_mode,stream)','mapped.data_ptr(),3 if use_ms else _keep_mode,stream)')])
sub(a/'nv20.py',[("window18.arm in ('U','V')","window18.arm in ('U','V','b','s')"),("if key not in ('U','V'):return","""assert counts['route21']==(38 if key in ('U','V') else 0),counts
    if key not in ('U','V','b','s'):return""")])
(a/'trace14dir').write_text((f/'root').read_text())
for name in ['analyze.py','collect.py','kl.py','tasks17.py','guard.sh','start.sh']:
 src=r/'lab'/name
 dest=f/'lab'/name
 s=src.read_text().replace(n.name,a.name).replace('18789','18817')
 if name=='start.sh':s=s.replace('hc14=2','hc14=0')
 if name=='analyze.py':
    s=s.replace('permutations(phase))*2','permutations(phase))').replace("rows=base+audit+read(q,'trace')",'rows=base+audit').replace("rows+=speed+read(q,'candidate')+read(q,'enhanced')",'rows+=speed')
    assert "read(q,'trace')" not in s
 dest.write_text(s)
shutil.copyfile(f/'root',f/'lab/trace-path')
for z in ('d7.py','rev2/k7_routes.py','session14.py','h12_pairmix.so','launch.py'):
 assert (n/z).read_bytes()==(a/z).read_bytes()
assert not (a/'engine.log').is_symlink()
print('Ready isolated auxiliary engine',a.name,flush=True)
