"""Install only a bit-exact faster collective in a stopped H12 copy."""
from pathlib import Path
import csv,importlib.util,json,re,argparse
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
TARGET='transport12.py'
FRESH=('scale16.py',)
KNOWN={
    'b254f30bcaffdd336ba0c5bda39fb28baaf9d383a407d4caa9eee7a6aaaaeca1',
    'cf4d829864af3a0da0f476095825089f28411edfb4a30107cddf52ea29bb7865',
    'a7dfdd0809376ad4bc9729ab54946a52e30cb9cc4099dd95683ab9f057413492',
    '32be38446310c5164e8ccefd06ba7d516d35c6b7608e63adb33eab7915f9a5ae',
}
VLLM={
    'model_executor/models/dflash2_sm75.py':'19ee682350bff98db320b5ac47886d5785761b78aa1497fe4442f1fc7e6bff3f',
    'distributed/device_communicators/custom_all_reduce.py':'2ef75e06c8bd933f6aa1785a266cd8492636a28f3026093e042a10d1035aba8e',
    'distributed/device_communicators/pynccl.py':'346cb2bbc501d45ca7b4bf1db093d336d17832fd7a889900d0651f2e98b0d866',
}
def patch(raw):
    assert digest(raw) in KNOWN
    s=raw.decode()
    lo=s.index('    from vllm.model_executor.models.dflash2_sm75 import (')
    hi=s.index('    variant=int(',lo)
    s=s[:lo]+'    import scale16\n'+s[hi:]
    lo=s.index('        h,s=encode_dflash2_mlp_sm75(')
    hi=s.index('        x,_=mlp.down_proj(h)',lo)
    s=s[:lo]+'        h,s=scale16.exchange(gu,mlp)\n'+s[hi:]
    compile(s,TARGET,'exec')
    return s.encode()

def verify(e,requested=None):
    for n,h in VLLM.items():
        assert digest((e/'.build/site/vllm'/n).read_bytes())==h,n
    hashes=json.loads((D/'verified.json').read_text())
    for name in ['scale11.py','libscale11.so','scale16.py','audit.py','benchscale.py','summary.csv','detail.json']:
        p=e/name if name in ('scale11.py','libscale11.so') else D/name
        assert digest(p.read_bytes())==hashes[name],p
    data=json.loads((D/'detail.json').read_text())
    assert len(data['ranks'])==2
    for rank in data['ranks']:
        assert rank['compared'][0]>=128*8*3072*5
        assert len(rank['statuses'])==2
        assert all(r['expandable'] and not r['legacy_export_status'] for r in rank['statuses'])
        assert min(rank['checks'][:3])>0 and rank['checks'][3]==0
    rows=list(csv.DictReader(open(D/'summary.csv')))
    candidates=[]
    for mode in ('cag',):
        if requested and mode!=requested:continue
        group={r['rank']:r for r in rows if r['variant']==mode}
        if sorted(group)!=['0','1','max']:continue
        if any(sum(r['errors'][mode])!=0 for r in data['ranks']):continue
        if any(int(r['bitdiff'])!=0 or int(r['pairs'])<21
               or int(r['wins'])<int(r['pairs'])*.8 or float(r['saving_us'])<2
               for r in group.values()):continue
        candidates.append((float(group['max']['saving_us']),mode))
    assert candidates,'No significant bit-exact scale exchange winner'
    return max(candidates)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert __debug__ and e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    store=e/'.scale16-before'
    for f in [store,e/TARGET,*[e/f for f in FRESH]]:
        assert f.resolve().is_relative_to(e) and not f.is_symlink() and f.resolve()==f
    if args.undo:
        old=(store/'original').read_bytes()
        manifest=json.loads((store/'manifest.json').read_text())
        assert digest(old)==manifest['old']
        for n,v in manifest['modified'].items():assert digest((e/n).read_bytes())==v,n
        if not args.dry_run:
            put(e/TARGET,old)
            for n in FRESH:(e/n).unlink()
            (store/'original').unlink()
            (store/'manifest.json').unlink();store.rmdir()
        print('H12Scale16 rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    assert not (e/'.scale15-before').exists()
    gain,mode=verify(e)
    old=(e/TARGET).read_bytes()
    writes={'scale16.py':(D/'scale16.py').read_bytes(),
            TARGET:patch(old)}
    if not args.dry_run:
        store.mkdir(mode=0o700)
        put(store/'original',old)
        manifest=dict(old=digest(old),modified={n:digest(b) for n,b in writes.items()})
        put(store/'manifest.json',json.dumps(manifest,indent=2).encode())
        completed=[]
        try:
            for f,d in writes.items():
                put(e/f,d);completed.append(f)
        except BaseException:
            for f in completed:
                if f==TARGET:put(e/TARGET,old)
                else:(e/f).unlink()
            (store/'original').unlink();(store/'manifest.json').unlink();store.rmdir()
            raise
    print('H12Scale16','dry' if args.dry_run else 'installed',e.name,mode,round(gain,3),flush=True)

if __name__=='__main__':main()
