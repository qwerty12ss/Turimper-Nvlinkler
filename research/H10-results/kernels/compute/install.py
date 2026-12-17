"""Only modify an offline H10 lab engine, using atomic inode replacements."""
import argparse, csv, hashlib, json, os, statistics, tempfile
from pathlib import Path
src=Path(__file__).resolve().parent
perf=src.parent.parent
ref=perf/'tp2-H9-final-1215'
linear='.build/site/vllm/model_executor/layers/linear.py'
def require(ok,why):
    if not ok:raise RuntimeError(why)
def digest(data):return hashlib.sha256(data).hexdigest()
def get4(which):
    if which=='H9':return 'H9','H9','H9'
    s=json.loads((src/'results4/choice.json').read_text())
    scores=s['scores']
    if which=='auto':which=s['selected']
    if which=='best':
        which=max((k for k in scores if k!='H9'),key=lambda k:scores[k]['median_delta_us'])
    t=scores[which]
    entries=[r for r in csv.DictReader((src/'results4/results.csv').open()) if r['variant']==which]
    require(len(entries)==6 and all(not int(r['bitdiff']) for r in entries),'missing exact #4 result')
    return which,t['route'],t['mix']
def get5(op,which):
    if which=='H9':return which,None
    s=json.loads((src/'results5/choice.json').read_text())[op]
    if which=='auto':which=s['selected']
    if which=='H9':return which,None
    rows=list(csv.DictReader((src/'results5/results.csv').open()))
    valid={}
    for name in s['candidates']:
        data=[r for r in rows if r['op']==op and r['variant']==name]
        if len(data)==2 and all(r['gain_us'] and not int(r['bitdiff']) for r in data):
            valid[name]=min(float(r['gain_us']) for r in data)
    if which=='best':which=max(valid,key=valid.get)
    require(which in valid,f'non-exact or missing result {op} {which}')
    return which,s['candidates'][which]
def patch(text,needle,add):
    require(text.count(needle)==1,'H9 source changed')
    return text.replace(needle,add+needle)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    for k in ('moe','out','qkvz'):
        parser.add_argument('--'+k,help='auto, best, H9 or explicit benchmark label; omitted keeps existing choice')
    parser.add_argument('--rollback',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    engine=args.engine.resolve()
    require(engine.is_dir() and engine!=ref and engine.is_relative_to(perf)
            and any('H10' in p.upper() for p in engine.relative_to(perf).parts),
            'must use a separate H10 lab copy below performance/')
    state=engine/'.h10_compute.json'
    old=json.loads(state.read_text()) if state.exists() else {'choices':{},'files':{}}
    def select(k):return 'H9' if args.rollback else (getattr(args,k) or old['choices'].get(k,'H9'))
    moe,route,kernel=get4(select('moe'))
    out,o=get5('out',select('out'))
    qkvz,q=get5('qkvz',select('qkvz'))
    choices=dict(moe=moe,out=out,qkvz=qkvz)
    print('H10 choices',choices,flush=True)
    desired={key:(ref/key).read_bytes() for key in ['route75.so','libmixed2.so','mixwrap.py',linear]}
    base=desired.copy()
    if moe!='H9':
        if route!='H9':desired['route75.so']=(src/'src4'/(route+'.so')).read_bytes()
        if kernel!='H9':desired['libmixed2.so']=(src/'src4'/(kernel+'.so')).read_bytes()
        needle='def combine(ids,fmt,prob,y,out):\n'
        text=desired['mixwrap.py'].decode()
        require(text.count(needle)==1,'unexpected combine')
        marker=""" if torch.cuda.is_current_stream_capturing():
  import wide
  mode=wide.mode
  _h10_counts[mode]=_h10_counts.get(mode,0)+1
  if _h10_counts[mode]==38:print('H10.4 captured',mode,'layers=38','route=ROUTE','mix=KERNEL',flush=True)
""".replace('ROUTE',route).replace('KERNEL',kernel)
        desired['mixwrap.py']=text.replace(needle,'_h10_counts={}\n'+needle+marker).encode()
    if o or q:
        desired['h10_gdn5.json']=json.dumps({'out':o,'qkvz':q}).encode()
        desired['h10_gdn5.py']=(src/'h10_gdn5.py').read_bytes()
        desired['dense5.so']=(src/'dense5.so').read_bytes()
        desired[linear]=patch(desired[linear].decode(),
         '        return self._gemm_impl(layer, x, layer.weight, bias)',"""
        if (getattr(layer,'prefix','') or '').endswith(('.linear_attn.out_proj','.linear_attn.in_proj_qkvz')):
            import h10_gdn5
            h10_y = h10_gdn5.maybe(layer,x,bias)
            if h10_y is not None:
                return h10_y
""").encode()
    managed=sorted(set(old['files'])|set(desired))
    for name in managed:
        dst=engine/name
        require(dst.parent.resolve().is_relative_to(engine) and not dst.is_symlink(),'unsafe linked path '+name)
        sha=digest(dst.read_bytes()) if dst.exists() else None
        original=digest(base[name]) if name in base else None
        require(sha==old['files'].get(name,original),'file changed externally '+name)
        if name.endswith('.py') and name in desired:compile(desired[name],name,'exec')
    changes={}
    for name in managed:
        dst=engine/name
        if name in desired:
            if dst.exists() and dst.read_bytes()==desired[name]:continue
            changes[name]=desired[name]
        else:changes[name]=None
    files={k:digest(v) for k,v in desired.items() if k not in base or base[k]!=v}
    changes[state.name]=json.dumps(dict(choices=choices,files=files),indent=2).encode() if files else None
    for name,data in changes.items():
        dst=engine/name
        print('replace' if data else 'remove',name,digest(data)[:15] if data else '')
        if args.dry_run:continue
        if data is None:dst.unlink(missing_ok=True);continue
        with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as t:
            tmp=Path(t.name);t.write(data)
        tmp.replace(dst)
if __name__=='__main__':main()
