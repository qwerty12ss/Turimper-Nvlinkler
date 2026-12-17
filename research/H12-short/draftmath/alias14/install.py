"""Install the D7 head inside its original allocation in stopped H12 copies only."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
SRC=Path('stage13.py')
FRESH=('libalias14.so','alias14.py','alias14.choice')
def patch(orig):
    a="        DynamicHead(d7,variants['head']).enable()"
    assert orig.count(a)==1 and 'alias14' not in orig
    hook="""        import alias14
        alias14.install(d7)"""
    new=orig.replace(a,hook).replace('saved-=24576*1664*2+512*4','saved-=24576*2+6144*4+512*4')
    compile(new,'alias14-patched.py','exec')
    return new
def verify(e,requested):
    files=json.loads((D/'verified.json').read_text())
    for name,value in files.items():
        if name in ('tree7.so','tree19.so','tree20.so'):continue
        f=D/name
        if not f.is_file():f=D.parent/name
        if not f.is_file():f=D.parent/'p13'/name
        if not f.is_file():f=D.parent/'head14'/name
        if not f.is_file() and name in ('online.so','refresh9.so'):f=e/name
        assert digest(f.read_bytes())==value,f
    assert digest((e/'tree7.so').read_bytes()) in (files['tree7.so'],files['tree19.so'],files['tree20.so']), 'current online10 kernel was not tested'
    assert json.loads((e/'stage13.choice').read_text())['head']==4
    if digest((e/SRC).read_bytes())!=files[SRC.name]:
        b=e/'.split13-before'
        assert digest((b/SRC).read_bytes())==files[SRC.name]
        assert digest((e/SRC).read_bytes())==json.loads((b/'manifest.json').read_text())['modified'][str(SRC)]
    checks={}
    with (D/'summary.csv').open() as f:
        for row in csv.DictReader(f):
            v=int(row['variant'])
            if requested is None and (v&2):continue
            if int(row['min_swaps'])<1 or int(row['promotions'])<50 or int(row['dynamic'])<500000000:continue
            if requested is not None and v!=requested:continue
            if int(row['compared'])<1000000 or int(row['pairs'])<9:continue
            if int(row['bitdiff'])!=0:continue
            if int(row['wins'])<.8*int(row['pairs']) or float(row['saving_us'])<=0:continue
            checks.setdefault(v,{})[int(row['gpu'])]=float(row['saving_us'])
    winners={v:min(g.values()) for v,g in checks.items() if set(g)=={3,4}}
    if not winners:raise RuntimeError('No verified winner. Both ranks must pass the full micro suite and each win at least 80% of pairs.')
    return max(winners,key=winners.get),winners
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
    store=e/'.alias14-before'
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
        print('H12 Alias rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    variant,winners=verify(e,args.variant)
    before=mainfile.read_bytes()
    writes={n:(D/n).read_bytes() for n in FRESH[:-1]}
    writes[FRESH[-1]]=f'{variant}\n'.encode()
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
    print('H12 Alias','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
