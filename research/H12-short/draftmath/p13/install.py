"""Install P13 only after isolated matrix and mutable-D7 projection checks."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap,ast,importlib.util
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('datt12_installer',D.parent/'install.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
put,digest,LAB=base.put,base.digest,base.LAB
ORIG=LAB/'tp2-H11-H11K-engine-1216'
SRC=Path('.build/site/vllm/model_executor/models/qwen3_dflash2.py')
LAY=SRC.parent.parent/'layers'
FRESH=('libp13.so','p13.py','librefresh13.so','stage13.py','stage13.choice')
DEFAULT={'o':0,'gate_up':1,'down':0,'fc':2,'head':4}

def patch(orig):
    token='        self.model.initialize_sm75_transport()\n'
    assert orig.count(token)==1 and 'stage13' not in orig and 'far11' not in orig
    hook='        import stage13\n        stage13.setup(self.model)\n'
    result=orig.replace(token,token+hook)
    compile(result,'p13-patched.py','exec')
    return result

def trusted_source(e,head):
    ref=(ORIG/SRC).read_bytes()
    cur=(e/SRC).read_bytes()
    if ref!=cur:
        backup=e/'.transport12-before'
        assert (backup/'original').read_bytes()==ref,'requires unmodified H11K or verified H12T'
        manifest=json.loads((backup/'manifest.json').read_text())
        assert digest(cur)==manifest['modified'][str(SRC)]
    if head:
        src=(e/'d7.py').read_text()
        assert (e/'method7').read_text().strip()=='-1'
        for anchor in ('N=24576','slim=w.index_select(0,chosen)','def init(w,rank):','def bind(x,w,rank):',
                       'torch.nn.functional.linear(x,slim)','def prepare(req):','def learn(tokens,count):',
                       'slots=torch.tensor(np.searchsorted(arr,tail).astype(np.int32)','tail=arr[-512:]',
                       'refresh.refresh9(','tree.online10(','slim.data_ptr(),chosen.data_ptr(),slots.data_ptr()'):
            assert anchor in src,anchor
        assert 'stage13' not in src and 'p13' not in src
        funcs={f.name:f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef)}
        assert set(('init','bind','prepare','learn'))<=set(funcs)

def verify(e,fc,head):
    trusted_source(e,head)
    choice={k:v for k,v in DEFAULT.items() if not (k=='fc' and not fc) and not (k=='head' and not head)}
    for file in ('flow-verified.json','verified.json'):
        hashes=json.loads((D/file).read_text())
        for name,value in hashes.items():
            src=(e/LAY/name if name in ('linear.py','utils.py') else
                 D.parent/name if name in ('bench.py','distribution.py') else D/name)
            assert src.is_file() and digest(src.read_bytes())==value,src
    labels=choice.keys()
    for path in ('summary.csv','flow.csv'):
        table=list(csv.DictReader((D/path).open()))
        for gpu in ('3','4'):
            for key in list(labels)+(['all','static'] if path=='flow.csv' else []):
                rows=[r for r in table if r['label']==key and r['gpu']==gpu and r.get('stage','paired')=='paired'
                      and int(r['variant'])==choice.get(key,-1)]
                if len(rows)!=1:raise RuntimeError(('projection missing',path,gpu,key))
                r=rows[0]
                assert int(r['compared'])>0 and int(r['bitdiff'])==0 and int(r['pairs'])>=11,r
                assert int(r['wins'])>=int(r['pairs'])*.8 and float(r['saving_us'])>0,r
                if path=='flow.csv':
                    assert int(r['head_recode_compared'])>=500000000 and int(r['fallback_compared'])>=1000000,r
    return choice
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--fc',action='store_true',help='Pack the target-state projection and restore on prefill')
    parser.add_argument('--head',action='store_true',help='Keep an additional 78 MiB dynamic D7 representation per GPU')
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    mainfile=e/SRC
    store=e/'.p13-before'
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
        print('P13 rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    choice=verify(e,args.fc,args.head)
    before=mainfile.read_bytes()
    writes={n:(D/n).read_bytes() for n in FRESH[:-1]}
    writes[FRESH[-1]]=(json.dumps(choice,sort_keys=True)+'\n').encode()
    writes[str(SRC)]=patch(before.decode()).encode()
    if not args.dry_run:
        store.mkdir(mode=0o700)
        put(store/'original',before)
        manifest=dict(original=digest(before),winner=choice,modified={f:digest(b) for f,b in writes.items()})
        put(store/'manifest.json',json.dumps(manifest,indent=2).encode())
        completed=[]
        try:
            for f,d in writes.items():
                put(e/f,d);completed.append(f)
        except BaseException:
            for f in completed:
                if f in FRESH:(e/f).unlink()
            raise
    print('H12 P13','dry-run' if args.dry_run else 'installed',choice,'net saved MiB',
          37.5+7.5*args.fc-78*args.head,flush=True)
if __name__=='__main__':main()
