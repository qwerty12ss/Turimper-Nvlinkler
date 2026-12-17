"""Install the measured lens15 winner over frozen v22 only in a stopped test copy."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap,ast,importlib.util
D=Path(__file__).resolve().parent
T=D.parent/'tuned'
spec=importlib.util.spec_from_file_location('datt12_installer',T/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
TARGET=('datt12.py',str(base.SRC))
FRESH=('liblens15.so','lens15.py','lens15.choice')
def once(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
def patch(datt,attention):
    original="    launch(candidate,q,k,v,table,lens,starts,so,sm,sl,scratch,scale)"
    datt=once(datt,original,'''    if candidate==22:
        import lens15
        if lens15.run(q,k,v,table,lens,starts,so,sm,sl,scratch,scale):
            return 2
'''+original)
    # The value 2 carries a matched lens15 shape across the existing v22
    # fallback. A mismatched final layout simply uses the original Triton reducer.
    original="    if use_3d:\n        split_active_window = ("
    attention=once(attention,original,'''    if _d12_done==2:
        import lens15
        if lens15.finish(out,segm_output_ptr,segm_max_ptr,segm_expsum_ptr,seqused_k,cu_seqlens_q):
            return
'''+original)
    for x,n in zip([datt,attention],TARGET):compile(x,n,'exec')
    return datt,attention

def verify(e):
    hashes=json.loads((D/'verified.json').read_text())
    for name in ('lens15.cu','lens15.py','liblens15.so','build.sh','benchlens.py','summary.csv',
                 'stress.csv','choice.json','timings.csv','datt12.cu','datt12.py','libdatt12.so','bench.py'):
        f=(D/name if (D/name).exists() else T/name)
        assert f.is_file() and digest(f.read_bytes())==hashes[name],name
    assert int((e/'datt12.choice').read_text())==22
    for name in ('libdatt12.so','datt12.py'):
        assert digest((e/name).read_bytes())==hashes[name]
    assert (e/base.SRC).read_text()==base.patch((e/'.datt12-before/original').read_text())
    expected=json.loads((D/'choice.json').read_text())
    assert len(expected)==3 and any(expected) and all(0<=v<=n for v,n in zip(expected,(12,8,6)))
    stress=list(csv.DictReader(open(D/'stress.csv')))
    for gpu in ('3','4'):
        rows=[r for r in stress if r['gpu']==gpu]
        assert len(rows)>=2513 and {int(r['qsize']) for r in rows}==set(range(9))
        assert not any(int(r[f]) for r in rows for f in ('partial','maxima','denom','output'))
    rows=[r for r in csv.DictReader(open(D/'summary.csv')) if r['stage']=='full']
    assert len(rows)==2 and {r['gpu'] for r in rows}=={'3','4'}
    for r in rows:
        assert list(ast.literal_eval(r['variant']))==expected
        assert int(r['bitdiff'])==0 and int(r['pairs'])>=21
        assert int(r['wins'])>=int(r['pairs'])*.8 and float(r['saving_us'])>.5
    return min(float(r['saving_us']) for r in rows)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert __debug__ and e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    store=e/'.lens15-before'
    for f in [store,*[e/f for f in FRESH+TARGET]]:
        assert f.resolve().is_relative_to(e) and not f.is_symlink() and f.resolve()==f
    if args.undo:
        old={n:(store/Path(n).name).read_bytes() for n in TARGET}
        manifest=json.loads((store/'manifest.json').read_text())
        for n,b in old.items():assert digest(b)==manifest['old'][n]
        for n,v in manifest['modified'].items():assert digest((e/n).read_bytes())==v,n
        if not args.dry_run:
            for n,b in old.items():put(e/n,b)
            for n in FRESH:(e/n).unlink()
            for n in TARGET:(store/Path(n).name).unlink()
            (store/'manifest.json').unlink();store.rmdir()
        print('H12Lens15 rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    gain=verify(e)
    old={n:(e/n).read_bytes() for n in TARGET}
    changed=patch(*(old[n].decode() for n in TARGET))
    writes={n:(D/n).read_bytes() for n in FRESH[:-1]}
    writes[FRESH[-1]]=(D/"choice.json").read_bytes()
    writes.update({n:b.encode() for n,b in zip(TARGET,changed)})
    if not args.dry_run:
        store.mkdir(mode=0o700)
        for n,b in old.items():put(store/Path(n).name,b)
        manifest=dict(old={n:digest(b) for n,b in old.items()},modified={n:digest(b) for n,b in writes.items()})
        put(store/'manifest.json',json.dumps(manifest,indent=2).encode())
        completed=[]
        try:
            for f,d in writes.items():
                put(e/f,d);completed.append(f)
        except BaseException:
            for f in completed:
                if f in old:put(e/f,old[f])
                else:(e/f).unlink()
            raise
    print('H12Lens15','dry-run' if args.dry_run else 'installed',json.loads(writes[FRESH[-1]]),'worst-rank paired gain in us',gain)
if __name__=='__main__':main()
