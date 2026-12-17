"""Install the measured exact static projection winners after all other stage13 patches."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
SRC=Path('stage13.py')
FRESH=('libstatic15.so','static15.py','static15.choice')
def patch(orig):
    a="    print('H12 P13 setup',variants,"
    assert orig.count(a)==1 and 'import static15' not in orig
    text=orig.replace(a,'    import static15\n    saved+=static15.setup(model)\n'+a)
    compile(text,str(SRC),'exec')
    return text

def verify(e):
    files=json.loads((D/'verified.json').read_text())
    # Mirror the explicit file layout recorded by the benchmark. Distinct
    # directories deliberately reuse build.sh and result filenames.
    sources={
        '': ('static15.py', 'static15.cu', 'benchstatic.py', 'build.sh', 'libstatic15.so', 'proof.py', 'proof.csv', 'summary.csv', 'timings.csv', 'control.json', 'choice.json'),
        '../p13': ('p13.py', 'libp13.so', 'bench13.py'),
        '../lane14': ('lane14.py', 'liblane14.so'),
        '../head14': ('head14.cu',),
        '..': ('bench.py', 'distribution.py'),
    }
    assert set(files)=={name for names in sources.values() for name in names}
    for folder,names in sources.items():
        for name in names:
            path=D/folder/name
            assert path.is_file() and digest(path.read_bytes())==files[name],path
    assert digest((e/'p13.py').read_bytes())==files['p13.py']
    assert digest((e/'libp13.so').read_bytes())==files['libp13.so']
    stamp=digest((e/SRC).read_bytes())
    for prev in ('.lane14-before','.alias14-before','.head14-before','.split13-before'):
        b=e/prev
        if not b.exists():continue
        assert stamp==json.loads((b/'manifest.json').read_text())['modified'][str(SRC)]
        stamp=digest((b/('original' if prev!='.split13-before' else SRC)).read_bytes())
    assert stamp==digest((D.parent/'p13'/SRC).read_bytes())
    baseline=json.loads((D/'control.json').read_text())
    p=json.loads((e/'stage13.choice').read_text())
    l=json.loads((e/'lane14.choice').read_text()) if (e/'lane14.choice').is_file() else {}
    if l:
        for name in ('lane14.py','liblane14.so'):assert digest((e/name).read_bytes())==files[name]
    rows=list(csv.DictReader(open(D/'summary.csv')))
    proof=list(csv.DictReader(open(D/'proof.csv')))
    assert sum(int(r['compared']) for r in proof)==277872640 and all(int(r['bad'])==0 for r in proof)
    options=json.loads((D/'choice.json').read_text())
    assert options and set(options)<=set(('o','gate_up','down','fc','qkv'))
    scores={}
    for name,v in options.items():
        assert 0<=v<=15
        actual=['lane14',l[name]] if name in l else ['p13',p[name]] if name in p else ['dense',0]
        assert baseline[name]==actual,(name,baseline[name],actual)
        check=[r for r in rows if r['label']==name and int(r['variant'])==v and r['stage']=='paired']
        assert len(check)==2 and {r['gpu'] for r in check}=={'3','4'}
        for row in check:
            assert int(row['bitdiff'])==0 and int(row['compared'])>=786432
            assert int(row['fallback'])>=165888 and int(row['saved'])>0
            assert int(row['pairs'])>=17 and int(row['wins'])>=int(row['pairs'])*.8
            assert float(row['saving_us'])>=.45
        scores[name]=min(float(r['saving_us']) for r in check)
    return options,scores
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--exclude-fc',action='store_true')
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert __debug__ and e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    mainfile=e/SRC
    store=e/'.static15-before'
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
        print('H12 Static15 rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    variant,winners=verify(e)
    if args.exclude_fc:
        variant.pop("fc",None);winners.pop("fc",None)
        assert variant,"No non-FC winners"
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
    print('H12 Static15','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
