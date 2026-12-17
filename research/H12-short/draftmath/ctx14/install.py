"""Install the exact five-layer context KV fusion in stopped H12 copies only."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
SRC=Path('.build/site/vllm/model_executor/models/qwen3_dflash.py')
RESHAPE=Path('.build/site/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py')
FRESH=('libctx14.so','ctx14.py','ctx14.choice')
def patch(orig):
    a='        all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)'
    assert orig.count(a)==1 and 'ctx14' not in orig and 'far11' not in orig
    hook="""        # H12C. Context K/V preparation only for the eight-token draft graph.
        if context_slot_mapping is not None and 1 <= num_ctx <= 8:
            import ctx14
            if ctx14.apply(self,context_states,context_positions,context_slot_mapping):
                return

"""
    new=orig.replace(a,hook+a)
    compile(new,'ctx14-patched.py','exec')
    return new
def verify(e,requested):
    files=json.loads((D/'verified.json').read_text())
    for name in ('benchctx.py','ctx14.cu','ctx14.py','libctx14.so','build.sh','summary.csv','timings.csv'):
        f=D/name
        assert digest(f.read_bytes())==files[name],f
    assert digest((e/RESHAPE).read_bytes())==files[RESHAPE.name]
    assert digest((D.parent/'bench.py').read_bytes())==files['bench.py']
    if digest((e/SRC).read_bytes())!=files[SRC.name]:
        b=e/'.rope12-before'
        assert digest((b/'original').read_bytes())==files[SRC.name]
        assert digest((e/SRC).read_bytes())==json.loads((b/'manifest.json').read_text())['modified'][str(SRC)]
    checks={}
    with (D/'summary.csv').open() as f:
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
    store=e/'.ctx14-before'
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
        print('H12C rollback',e.name,flush=True)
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
    print('H12C','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
