"""Install the optional exact grouped residual transport in stopped H12 copies only."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
sys.path.append(str(D.parent))
from install import LAB,put,digest
SRC=Path('.build/site/vllm/model_executor/models/qwen3_dflash2.py')
AUX=SRC.with_name('dflash2_sm75.py')
FRESH=('transport12.py','transport12.choice')
def patch(orig):
    a='    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:'
    assert orig.count(a)==1 and 'transport12' not in orig and 'far11' not in orig
    hook="""    def forward(self,input_ids,positions,input_embeds=None):
        # H12T. Only DFlash2, full single-request SM75 graph with K7.
        import transport12
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        result = transport12.fast(self,positions,input_embeds)
        if result is not None:
            return result
        return super().forward(input_ids,positions,input_embeds)

"""
    new=orig.replace(a,hook+a)
    compile(new,'transport12-patched.py','exec')
    return new
def verify(e,requested):
    files=json.loads((D/'transport-verified.json').read_text())
    for name in ('benchtransport.py','bench.py','transport12.py','transport-summary.csv','transport-timings.csv',SRC.name,AUX.name):
        f=e/SRC if name==SRC.name else (e/AUX if name==AUX.name else (D.parent/name if name=='bench.py' else D/name))
        assert digest(f.read_bytes())==files[name],f
    checks={}
    with (D/'transport-summary.csv').open() as f:
        for row in csv.DictReader(f):
            v=int(row['variant'])
            if requested is not None and v!=requested:continue
            if int(row['compared'])<29491200 or int(row['pairs'])<9:continue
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
    store=e/'.transport12-before'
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
        print('H12T rollback',e.name,flush=True)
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
    print('H12T','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
