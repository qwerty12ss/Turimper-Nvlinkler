"""Install the selected P13 projection geometries in stopped H12 copies only."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
SRC=Path('stage13.py')
FRESH=('liblane14.so','lane14.py','stage_lane14.py','lane14.choice')
def patch(orig):
    a="    print('H12 P13 setup',variants,"
    assert orig.count(a)==1 and 'stage_lane14' not in orig
    hook="""    import stage_lane14
    saved+=stage_lane14.setup(model,variants)
"""
    new=orig.replace(a,hook+a)
    compile(new,'lane14-patched.py','exec')
    return new
def verify(e,requested):
    files=json.loads((D/'verified.json').read_text())
    for name,value in files.items():
        f=D/name
        if not f.is_file():f=D.parent/name
        if not f.is_file():f=D.parent/'p13'/name
        if name in ('linear.py','utils.py'):f=e/'.build/site/vllm/model_executor/layers'/name
        assert digest(f.read_bytes())==value,f
    enabled=json.loads((e/'stage13.choice').read_text())
    stamp=digest((e/SRC).read_bytes())
    for prev in ('.alias14-before','.head14-before','.split13-before'):
        b=e/prev
        if not b.exists():continue
        assert stamp==json.loads((b/'manifest.json').read_text())['modified'][str(SRC)]
        stamp=digest((b/('original' if prev!='.split13-before' else SRC)).read_bytes())
    assert stamp==files[SRC.name]
    checks={}
    with (D/'summary.csv').open() as f:
        for r in csv.DictReader(f):
            v=int(r['variant']);label=r['label']
            if label!='qkv' and label not in enabled:continue
            if requested is not None and v!=requested:continue
            if r['stage']!='paired' or int(r['pairs'])<13 or int(r['compared'])<500000:continue
            if int(r['bitdiff'])!=0 or int(r['wins'])<.85*int(r['pairs']) or float(r['saving_us'])<.25:continue
            checks.setdefault((label,v),{})[int(r['gpu'])]=float(r['saving_us'])
    scores={key:min(g.values()) for key,g in checks.items() if set(g)=={3,4}}
    options={}
    for label in sorted(set(k[0] for k in scores)):
        eligible=[v for (k,v) in scores if k==label]
        v=max(eligible,key=lambda j:scores[label,j]-.08*bool(j&2))
        options[label]=v
    if not options:raise RuntimeError('No verified projection winner')
    return options,{name:round(scores[name,j],3) for name,j in options.items()}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--variant',type=int)
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    mainfile=e/SRC
    store=e/'.lane14-before'
    for f in [mainfile,store,*[e/f for f in FRESH]]:
        assert f.resolve().is_relative_to(e) and not f.is_symlink() and f.resolve()==f
    if args.undo:
        old=(store/'original').read_bytes()
        manifest=json.loads((store/'manifest.json').read_text())
        assert digest(old)==manifest['original']
        for f,d in manifest['modified'].items():
            assert digest((e/f).read_bytes())==d,(f,'changed since install')
        if not args.dry_run:
            put(mainfile,old)
            for name in FRESH:(e/name).unlink()
            (store/'original').unlink()
            (store/'manifest.json').unlink()
            store.rmdir()
        print('H12 L14 rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    variant,winners=verify(e,args.variant)
    before=mainfile.read_bytes()
    writes={n:(D/n).read_bytes() for n in FRESH[:-1]}
    writes[FRESH[-1]]=(json.dumps(variant,sort_keys=True)+'\n').encode()
    writes[str(SRC)]=patch(before.decode()).encode()
    if not args.dry_run:
        store.mkdir(mode=0o700)
        put(store/'original',before)
        manifest=dict(original=digest(before),winner=variant,modified={f:digest(b) for f,b in writes.items()})
        put(store/'manifest.json',json.dumps(manifest,indent=2).encode())
        completed=[]
        try:
            for f,d in writes.items():
                put(e/f,d);completed.append(f)
        except BaseException:
            for f in completed:
                if f in FRESH:(e/f).unlink()
            raise
    print('H12 L14','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
