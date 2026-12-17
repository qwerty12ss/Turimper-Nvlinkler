"""Install only a measured mixed-MoE candidate in a stopped, private H12 lab checkout."""
import os,hashlib,argparse,csv,json,tempfile,shutil,re
from pathlib import Path
assert __debug__
HERE=Path(__file__).parent.resolve()
PERF=HERE.parents[2]/'reports/qwen4-35b-sm75-tp2-20261204/performance'
REF=PERF/'tp2-H11-H11K-engine-1216'
FUSED='.build/site/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py'
BKP='.h12-moe'
def digest(b):return hashlib.sha256(b).hexdigest()
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def real(d):
    assert (d.parent==PERF and re.fullmatch(r'tp2-H12-round[1-9][0-9]?-engine-1216',d.name)) or d.parent==HERE/'sandboxes'
    assert d.is_dir() and d.resolve()==d and (d/'STOP').is_file() and not (d/'STOP').is_symlink()
def place(p,b):
    if b is None:p.unlink()
    else:
        with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as t:
            t.write(b)
            t.flush()
        os.chmod(t.name,0o700 if p.suffix=='.so' else 0o600)
        os.replace(t.name,p)
def candidate(test,value):
    if not value:return None
    d=HERE/(test+'-results')
    hashes={}
    for line in (d/'pass.sha256').read_text().splitlines():
        sha,name=line.split()
        assert name==Path(name).name
        # The binary is the object being installed. Never install a rebuilt one.
        if name.endswith('.so'):assert digest((HERE/name).read_bytes())==sha
        hashes[name]=sha
    assert {test+'.so','run.py','bench.py','sweep.py'}<=set(hashes)
    table=json.loads((d/'choice.json').read_text())
    name=table['selected'] if value=='auto' else value
    if name=='H11K':return None
    rows=[r for r in csv.DictReader(open(d/'checks.csv')) if r['variant']==name]
    assert len(rows)==6 and all(int(r['bitdiff'])==0 for r in rows)
    assert {(int(r['k']),int(r['gpu'])) for r in rows}=={(k,g) for k in (128,256,512) for g in (3,4)}
    assert name in table['scores'],'Only separately verified candidates or auto'
    a=table['variants'][name]
    assert a['name']==name
    return a
def plan(d,s,m,stem='mem'):
    real(d)
    assert not (d/BKP).exists()
    assert digest((d/'libmixed2.so').read_bytes())=='a33aebd8059a2deba9154415e96e76672fd0070675f4d9fbd9039630f8604019'
    assert digest((d/'route75.so').read_bytes())=='0eacb04540732c363abc2b39982dd45db0744c3ad08056bfa7f2a61b27f718e1'
    if not (s or m):return {}
    code=(d/'mixwrap.py').read_text()
    assert code==(REF/'mixwrap.py').read_text()
    install={}
    init=''
    if m:
        assert stem in ('mem','out','joint','both') and stem.isidentifier()
        a,b=m['mix13'],m['mix2']
        assert isinstance(a,int) and isinstance(b,int) and (a or b)
        install['h12_mem.so']=(HERE/(stem+'.so')).read_bytes()
        init+="h12mem=ct.CDLL(str(Path(__file__).resolve().with_name('h12_mem.so')))\nh12mem.w13x.argtypes=h12mem.w2x.argtypes=[P]*3+[I]+[P]*8+[I,P]\n"
        if a:
            code=once(code,' rc=lib.w13(plan[0]'," assert split==4\n rc=h12mem.w13x(plan[0]")
            code=once(code,'),split,torch.cuda.current',f'),{a},torch.cuda.current')
        if b:
            code=once(code,' rc=lib.w2(plan[0]'," assert variant==21\n rc=h12mem.w2x(plan[0]")
            code=once(code,'),variant,torch.cuda.current',f'),{b},torch.cuda.current')
    if s:
        z=s['sumchoice']
        assert isinstance(z,int) and z in [a*10000+w*1000+b for a in range(3) for w,b in [(1,128),(2,64),(2,128),(4,32),(4,64)]]
        masks=z//10000==2
        install['h12_sum.so']=(HERE/'sum.so').read_bytes()
        init+="h12sum=ct.CDLL(str(Path(__file__).resolve().with_name('h12_sum.so')))\nh12sum.sum12_launch.argtypes=[P]*7+[I,P]\n"
        code=once(code,'def combine(ids,fmt,prob,y,out):','def combine(ids,fmt,prob,y,out,logical,count):')
        code=once(code,' rc=lib.combine(*(a.data_ptr() for a in (ids,fmt,prob,y,out)),torch.cuda.current_stream().cuda_stream)',
             f''' assert logical.dtype==ids.dtype==count.dtype==torch.int32 and logical.is_contiguous()
 assert count.numel()>={6 if masks else 1} and y.data_ptr()%8==out.data_ptr()%8==0
 rc=h12sum.sum12_launch(*(a.data_ptr() for a in (ids,fmt,logical,count,prob,y,out)),{z},torch.cuda.current_stream().cuda_stream)''')
        f=(d/FUSED).read_text()
        f=once(f,'mixwrap.combine(custom[0],emap,custom[1],y,output)','mixwrap.combine(custom[0],emap,custom[1],y,output,logical,plan[1])')
        install[FUSED]=f.encode()
        if masks:
            route=(d/'mixed.py').read_text()
            route=once(route,"joint_lib=ct.CDLL(str(here/'route75.so'))","joint_lib=ct.CDLL(str(here/'h12_sum.so'))")
            route=once(route,'joint_lib.prepare_joint.argtypes','joint_lib.prepare_mask12.argtypes')
            route=once(route,'check(joint_lib.prepare_joint(','check(joint_lib.prepare_mask12(')
            route=once(route,'count=ids.new_empty(1)','count=ids.new_empty(6)')
            install['mixed.py']=route.encode()
    flags=(s and s['sumchoice'] or 0,m and m['mix13'] or 0,m and m['mix2'] or 0)
    init+=f"print('H12 MoE sum W13 W2',{flags!r},flush=True)\n"
    code=once(code,'def prepare(ids,fmt):',init+'def prepare(ids,fmt):')
    install['mixwrap.py']=code.encode()
    for path,b in install.items():
        p=d/path
        assert p.resolve()==p and not p.is_symlink() and p.parent.resolve().is_relative_to(d)
        if path.endswith('.so'):assert not p.exists()
        else:compile(b,str(p),'exec')
    return install

def commit(d,files,summary):
    real(d)
    if not files:return
    q=d/BKP
    q.mkdir(mode=0o700)
    recs=[]
    for i,(name,code) in enumerate(files.items()):
        p=d/name
        prior=None
        if p.exists():
            old=p.read_bytes()
            (q/str(i)).write_bytes(old)
            prior=digest(old)
        recs.append(dict(path=name,before=prior,after=digest(code)))
    (q/'manifest.json').write_text(json.dumps(dict(choice=summary,files=recs),indent=2))
    done=[]
    try:
        for i,(name,b) in enumerate(files.items()):
            real(d);place(d/name,b);done.append((name,i))
    except BaseException:
        for name,i in reversed(done):
            p=q/str(i);place(d/name,p.read_bytes() if p.exists() else None)
        raise
def undo(d,dry=False):
    real(d)
    q=d/BKP;assert not q.is_symlink() and q.resolve()==q
    files=json.loads((q/'manifest.json').read_text())['files']
    saved={}
    for i,r in enumerate(files):
        name=r['path'];p=d/name
        assert name in ('mixwrap.py','mixed.py','h12_mem.so','h12_sum.so',FUSED)
        assert p.resolve()==p and digest(p.read_bytes())==r['after']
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
    a.add_argument('--sum',nargs='?',const='auto')
    a.add_argument('--mem',nargs='?',const='auto')
    a.add_argument('--undo',action='store_true')
    a.add_argument('--dry-run',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    if x.undo:
        undo(d,x.dry_run)
        print('H12 MoE restored' if not x.dry_run else 'Restore dry-run')
    else:
        assert x.sum or x.mem
        s=candidate('sum',x.sum);m=candidate('mem',x.mem)
        files=plan(d,s,m)
        info=dict(sum=s,mem=m)
        if not x.dry_run:commit(d,files,info)
        print('H12 MoE',info,'dry' if x.dry_run else 'files',len(files))
