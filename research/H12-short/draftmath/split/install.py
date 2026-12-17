"""Install the exact H12S split-K6 and fused preparation in a stopped P13+transport copy."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap,ast,importlib.util
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
TARGET=('transport12.py','stage13.py')
FRESH=('libsplit13.so','split13.py')
def once(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
def patch(transport,stage):
    transport=once(transport,'import torch\n','import torch\nimport split13\n')
    transport=once(transport,'cv.kernel_projection.weight.shape==(512,2048)','cv.kernel_projection.weight.shape==(512,1664)')
    transport=once(transport,'        x,d=a.prepare(x)','''        x,d=split13.launch(9,x,a.kernel_projection.weight,a.base_kernel[0],False)
        d=d[:,1]''')
    transport=once(transport,'        d=b.kernel_projection(x).reshape(8,2,2,128)','        x,d=split13.launch(9,x,b.kernel_projection.weight,b.base_kernel[0],True)')
    transport=once(transport,'        x=prepare(x,b.base_kernel[0],d[:,0],variant)\n','')
    hook='''    # H12S. The K7 fast path loads the packed weights directly. Restore
    # shape and bits before delegating arbitrary non-K7 inputs to vLLM.
    import split13
    def fallback(old):
        def run(layer,x,w,bias):
            return old(layer,x,decompress(w),bias)
        return run
    for layer in model.layers:
        for cv in (layer.attention_conv,layer.mlp_conv):
            mod=cv.kernel_projection
            assert mod.weight.shape==(512,2048) and mod.weight.dtype==torch.float16
            assert mod.bias is None and not getattr(mod,'use_skinny_gemm',False)
            assert mod.quant_method._gemm_impl.__name__=='cuda_unquantized_gemm'
            packed=split13.pack(mod.weight,2)
            saved+=mod.weight.nbytes-packed.nbytes
            mod.weight.data=packed
            mod.quant_method._gemm_impl=fallback(mod.quant_method._gemm_impl)
    print('H12S packed 10 projection matrices, variant 9',torch.cuda.current_device(),flush=True)
'''
    stage=once(stage,'    saved=activate(linears,variants)\n','    saved=activate(linears,variants)\n'+hook)
    for x,n in zip([transport,stage],TARGET):compile(x,n,'exec')
    return transport,stage
def verify():
    hashes=json.loads((D/'verified.json').read_text())
    for name,value in hashes.items():
        src=D/name
        if not src.is_file():src=D.parent/name
        if not src.is_file():src=D.parent/'p13'/name
        assert src.is_file() and digest(src.read_bytes())==value,src
    rows=[r for r in csv.DictReader(open(D/'summary.csv')) if r['variant']=='9']
    assert len(rows)==2 and {r['gpu'] for r in rows}=={'3','4'}
    for r in rows:
        assert int(r['compared'])>=9830400 and int(r['bitdiff'])==0 and int(r['pairs'])>=13
        assert int(r['wins'])>=int(r['pairs'])*.8 and float(r['saving_us'])>0
    return min(float(r['saving_us']) for r in rows)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    store=e/'.split13-before'
    for f in [store,*[e/f for f in FRESH+TARGET]]:
        assert f.resolve().is_relative_to(e) and not f.is_symlink() and f.resolve()==f
    if args.undo:
        old={n:(store/n).read_bytes() for n in TARGET}
        manifest=json.loads((store/'manifest.json').read_text())
        for n,b in old.items():assert digest(b)==manifest['old'][n]
        for n,v in manifest['modified'].items():assert digest((e/n).read_bytes())==v,n
        if not args.dry_run:
            for n,b in old.items():put(e/n,b)
            for n in FRESH:(e/n).unlink()
            for n in TARGET:(store/n).unlink()
            (store/'manifest.json').unlink();store.rmdir()
        print('H12S rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    gain=verify()
    for n in ('p13.py','libp13.so','stage13.py'):
        assert (e/n).read_bytes()==(D.parent/'p13'/n).read_bytes(),n
    assert (e/'transport12.py').read_bytes() in [(d/'transport12.py').read_bytes() for d in [D.parent,D.parent/'compact']]
    old={n:(e/n).read_bytes() for n in TARGET}
    changed=patch(*(old[n].decode() for n in TARGET))
    writes={n:(D/n).read_bytes() for n in FRESH}
    writes.update({n:b.encode() for n,b in zip(TARGET,changed)})
    if not args.dry_run:
        store.mkdir(mode=0o700)
        for n,b in old.items():put(store/n,b)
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
    print('H12S','dry-run' if args.dry_run else 'installed','variant 9','worst-rank paired gain in us',gain,'saved MiB 3.75')
if __name__=='__main__':main()
