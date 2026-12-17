"""Apply verified slots 5, 6, 7 and gate16 to a stopped R5-equivalent lab clone.

No GPU allocation. Validate the entire sequence in a disposable, file-limited
copy first. A failed stage rolls back preceding changes from this command.
"""
import json,argparse,tempfile,shutil,hashlib
from pathlib import Path
import stage5_install as W
import stripe_install as S
import active_install as A
import bank_install as B
import gate_install as G

assert __debug__
STAGES={
    'words':(W.PERM,W.accepted,W.prepared5,W.save5,W.undo5),
    'stripes':(S.STRIPE,S.winner,S.stripe_files,S.store_stripe,S.revert_stripe),
    'active13':(A.ACTIVE,A.accepted13,A.files13,A.store13,A.undo13),
    'bank2':(B.BANK,B.accepted2,B.files2,B.store2,B.undo2),
    'gate16':(G.ROLL,G.validate,G.files_for,G.store_gate,G.undo_gate),
}
def desired():
    chosen={}
    for name,row in STAGES.items():
        d=B.HERE/(name+'-results')
        p=d/'pass.sha256'
        if not p.is_file():
            print(name,'skipped, no verified result')
            continue
        assert p.resolve()==p
        files={}
        for line in p.read_text().splitlines():
            sig,f=line.split()
            assert (B.HERE/f).resolve().is_relative_to(B.HERE)
            assert sig==hashlib.sha256((B.HERE/f).read_bytes()).hexdigest(),f
            files[f]=sig
        assert d.name+'/choice.json' in files
        key=json.loads((d/'choice.json').read_text())['selected']
        print(name,'selected',key)
        if key in (None,'unchanged'):continue
        cfg=row[1]()
        if name=='stripes':chosen.pop('words',None)
        chosen[name]=cfg
    return chosen

def installed(d):
    return [name for name,(manifest,*_) in STAGES.items() if (d/manifest).exists()]

def basic(d):
    B.real(d)
    if installed(d):raise RuntimeError(('slot already installed',installed(d)))
    assert B.W.config(d)==dict(merged=110001,grouped=111182,keep=4)
    for name in (B.LIB,S.STRIPELIB,A.LIB13,B.LIB2,G.GATE_LIB,G.GATE_HELP):
        assert not (d/name).exists() and not (d/name).is_symlink(),name

def apply(d,chosen):
    basic(d)
    done=[]
    try:
        for name,cfg in chosen.items():
            B.real(d)
            _,_,prepare,save,undo=STAGES[name]
            delta=prepare(d,cfg)
            save(d,delta,cfg)
            done.append(undo)
            for path,b in delta.items():assert (d/path).read_bytes()==b
        assert installed(d)==list(chosen)
    except BaseException:
        for undo in reversed(done):undo(d)
        raise

def restore(d):
    B.real(d)
    names=installed(d)
    assert 'words' not in names or 'stripes' not in names
    for name in reversed(names):STAGES[name][-1](d)
    basic(d)

def simulate(d,chosen):
    basic(d)
    folder=B.HERE/'sandboxes'
    folder.mkdir(mode=0o700,exist_ok=True)
    names={'profiles/512.json','mix.json','runtime','h12_combine.so','h12_merge.so','h12_sum.so',
           B.RUN,B.TOP,B.OPT,B.SLOT+'/manifest.json',B.BACK+'/manifest.json'}
    for stage in ('pairmix','keep8'):
        names.update(B.ALLOW4[stage])
        names.add(B.backup(stage)+'/manifest.json')
    if 'gate16' in chosen:names.update(G.BASELINE)
    with tempfile.TemporaryDirectory(dir=folder) as td:
        tmp=Path(td)
        for name in names:
            p=d/name
            assert p.resolve()==p and p.is_file()
            (tmp/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,tmp/name)
        (tmp/'STOP').touch()
        apply(tmp,chosen)
        restore(tmp)
        for name in names:assert (tmp/name).read_bytes()==(d/name).read_bytes()
    try:folder.rmdir()
    except OSError:pass

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('engine',type=Path)
    opt=a.add_mutually_exclusive_group()
    opt.add_argument('--dry-run',action='store_true');opt.add_argument('--undo',action='store_true')
    x=a.parse_args();d=x.engine.resolve()
    B.real(d)
    if x.undo:restore(d);print('Removed all measured slot 5-7 changes')
    else:
        cfg=desired()
        simulate(d,cfg)
        if not x.dry_run:apply(d,cfg)
        print('H12 slots 5-7','dry' if x.dry_run else 'installed',json.dumps(cfg,sort_keys=True))
