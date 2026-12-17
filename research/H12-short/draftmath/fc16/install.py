"""Install exact dual-input TP2 FC16 after the other stage13 patches."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
SRC=Path('stage13.py')
FRESH=('libfc16.so','fc16.py','fc16.choice')
def patch(orig):
    a="    print('H12 P13 setup',variants,"
    assert orig.count(a)==1 and 'import fc16' not in orig
    text=orig.replace(a,'    import fc16\n    fc16.setup(model)\n'+a)
    compile(text,str(SRC),'exec')
    return text

def verify(e):
    files=json.loads((D/'verified.json').read_text())
    # Mirror the explicit file layout recorded by the benchmark. Distinct
    # directories deliberately reuse build.sh and result filenames.
    sources={
        '': ('fc16.py', 'fc16.cu', 'benchfc.py', 'libfc16.so', 'build.sh', 'summary.csv', 'detail.json', 'choice.json'),
        '../p13': ('p13.py', 'p13.cu', 'libp13.so', 'bench13.py'),
        '../lane14': ('lane14.py', 'lane14.cu', 'liblane14.so'),
    }
    assert set(files)=={name for names in sources.values() for name in names}
    for folder,names in sources.items():
        for name in names:
            path=D/folder/name
            assert path.is_file() and digest(path.read_bytes())==files[name],path
    assert digest((e/'p13.py').read_bytes())==files['p13.py']
    assert digest((e/'libp13.so').read_bytes())==files['libp13.so']
    stamp=digest((e/SRC).read_bytes())
    for prev in ('.static15-before','.lane14-before','.alias14-before','.head14-before','.split13-before'):
        b=e/prev
        if not b.exists():continue
        assert stamp==json.loads((b/'manifest.json').read_text())['modified'][str(SRC)]
        stamp=digest((b/('original' if prev!='.split13-before' else SRC)).read_bytes())
    assert stamp==digest((D.parent/'p13'/SRC).read_bytes())
    if (e/'static15.choice').exists():
        assert 'fc' not in json.loads((e/'static15.choice').read_text()),'FC16 requires static15 --exclude-fc'
    p=json.loads((e/'stage13.choice').read_text())
    l=json.loads((e/'lane14.choice').read_text()) if (e/'lane14.choice').is_file() else {}
    if 'fc' in l:
        for name in ('lane14.py','liblane14.so'):assert digest((e/name).read_bytes())==files[name]
    actual=['lane14',l['fc']] if 'fc' in l else ['p13',p['fc']]
    chosen=json.loads((D/'choice.json').read_text())
    assert chosen and chosen['input'] in ('ca','nccl') and chosen['output'] in ('ca','nccl')
    assert 0<=chosen['variant']<12
    mode=f"{chosen['variant']}_{chosen['input']}_{chosen['output']}"
    data=json.loads((D/'detail.json').read_text())
    assert len(data)==2
    for rank in data:
        assert actual==rank['baseline'] and rank['errors']['ref']==[0,0]
        assert rank['errors'][mode]==[0,0]
        negative=[e for n,e in rank['errors'].items() if '_same_' in n]
        assert negative and all(e[1]>0 for e in negative)
    rows=[r for r in csv.DictReader(open(D/'summary.csv')) if r['variant']==mode]
    assert len(rows)==3 and {r['rank'] for r in rows}=={'0','1','max'}
    for r in rows:
        assert int(r['compared'])==48*8*2048 and int(r['pairs'])==17
        assert int(r['bitdiff_same'])==int(r['bitdiff_distinct'])==0
        assert int(r['wins'])>=14 and float(r['saving_us'])>1.0
    return chosen,min(float(r['saving_us']) for r in rows)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert __debug__ and e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    mainfile=e/SRC
    store=e/'.fc16-before'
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
        print('H12 FC16 rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    variant,winners=verify(e)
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
    print('H12 FC16','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
