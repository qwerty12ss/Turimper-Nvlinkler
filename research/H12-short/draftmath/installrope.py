"""Install the optional exact head norm + RoPE fusion in stopped H12 copies only."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
from install import D,LAB,put,digest
SRC=Path('.build/site/vllm/model_executor/models/qwen3_dflash.py')
FRESH=('librope12.so','rope12.py','rope12.choice')
def patch(orig):
    a='        # Per-head RMSNorm\n        q_shape, k_shape = q.shape, k.shape'
    b='\n\n        if self.v_scale is not None:'
    assert orig.count(a)==orig.count(b)==1 and 'rope12' not in orig and 'far11' not in orig
    i,j=orig.index(a),orig.index(b)
    hook="""        # H12R. DFlash2 K7 SM75. Retain the intermediate FP16 rounding.
        import rope12
        h12_qk = rope12.apply(self,positions,qkv)
        if h12_qk is not None:
            q, k = h12_qk
        else:
"""
    new=orig[:i]+hook+textwrap.indent(orig[i:j],'    ')+orig[j:]
    compile(new,'rope12-patched.py','exec')
    return new
def verify(e,requested):
    files=json.loads((D/'rope-verified.json').read_text())
    for name in ('benchrope.py','buildrope.sh','rope12.cu','rope12.py','librope12.so','rope-summary.csv','rope-timings.csv',SRC.name):
        f=e/SRC if name==SRC.name else D/name
        assert digest(f.read_bytes())==files[name],f
    checks={}
    with (D/'rope-summary.csv').open() as f:
        for row in csv.DictReader(f):
            v=int(row['variant'])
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
    store=e/'.rope12-before'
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
        print('H12R rollback',e.name,flush=True)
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
    print('H12R','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
