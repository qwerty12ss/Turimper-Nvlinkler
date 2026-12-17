"""Paired warm real requests, one image. Only private 18753."""
import hashlib,struct,json,time,sys,secrets,os,gzip,ast,re,statistics as st
from pathlib import Path
import requests
E=Path.cwd()
H=Path(__file__).resolve().parent
assert E.name=='tp2-H13-lab-engine-1216'
sys.path[:0]=[str(H.parent/'H11-tests/apc'),str(H.parent/'H12-short')]
import client as C, inputs as I
from jobs import extra
from inputs import Case,Data
C.ENG=E
raw=Path((H/'trace-path').read_text().strip())
assert raw.parent==Path('/dev/shm') and raw.is_dir()
jobs=ast.literal_eval(next(n.value for n in ast.parse((H.parent/'H12-short/brief.py').read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='jobs'))
jobs.update(extra)
jobs.update(fox=I.judge)
def atomic(file,value):
    f=E/file
    tmp=f.with_suffix('.h13tmp')
    tmp.write_text(str(value));tmp.replace(f)
def data_at(k):
    data=Data()
    if k==128:return data
    text=gzip.decompress((I.ARCHIVE/('256.diffedit.txt.gz' if k==256 else '512.jsonedit.txt.gz')).read_bytes()).decode()
    tok=I.mat.encoding()
    target=k*1024-96
    old=data.pre
    textids=tok.encode_ordinary(text)
    num=target-len(data.render(Case('text'))[0])
    for _ in range(7):
        data.pre=tok.decode(textids[:num],errors='ignore')+'\n'+old
        n=len(data.render(Case('text'))[0])
        if n==target:break
        num+=target-n
    assert abs(n-target)<4 and n<546816
    return data
def write_run(v,k,kind,path):
    search='S' if k>=256 else 'B'
    cfg=dict(mode=v,fast_plan=os.getenv('FAST_PLAN')=='1',trace=kind!='clean',verify=kind=='verify',name=path.name)
    if kind=='audit':cfg['audit']=str(path)
    for f,val in {'policy12':138,'state/mode':'B','which6':search,'active7.json':json.dumps(dict(mode='L',meter=False,audit=kind=='audit',path=str(path))),'mode13':json.dumps(cfg),'job':path.name}.items():
        atomic(f,val)
def flags():
    assert not (E/'STOP').exists() and (E/'policy12').read_text()=='138'
    cfg=json.loads((E/'active7.json').read_text())
    assert cfg['mode']=='L' and not cfg['meter'] and Path(cfg['path']).is_relative_to(raw)
    return (E/'engine.log').stat().st_size
C.flags=flags
def last(g):
    path=E/f'time13-{g}.jsonl'
    return path.read_text().splitlines()[-1] if path.exists() and path.stat().st_size else '{}'
class Keep(dict):
    def setdefault(self,key,val):
        self.last=val
        return val
def main():
    name=sys.argv[1]
    assert re.fullmatch('[a-zA-Z0-9_-]+',name)
    out=H/'results'/name
    out.mkdir(exist_ok=False,parents=True)
    k=int(sys.argv[2])
    plan=sys.argv[3].split(',')
    data=data_at(k);C.memory()
    saltfile=H/f'salt{k}'
    if not saltfile.exists() or '--new' in sys.argv:saltfile.write_text(secrets.token_hex(24))
    salt=saltfile.read_text()
    seen=Keep();prior=[]
    if name=="time128":plan.insert(0,"0:warm:text")
    hist=H/f'hist{k}.json'
    if hist.exists() and '--new' not in sys.argv:
        for j in json.loads(hist.read_text()):
            c=Case(j,'F',jobs[j]);prior.append((c,data.render(c)[0]))
    refs={}
    with requests.Session() as s:
        s.trust_env=False;s.headers['Authorization']='Bearer '+(E/'state/key').read_text()
        for i,desc in enumerate(plan):
            mode,kind,job=desc.split(':')
            case=Case(job,'F',jobs[job])
            path=raw/f'{name}-{i:03d}-{job}-{mode}'
            path.mkdir()
            write_run(int(mode),k,kind,path)
            t0=C.flags();start=time.time()
            row=C.run_case(s,data,case,salt,prior,seen)
            log=C.peek(t0)
            ids,txt,_=seen.last
            if len(prior)>4:prior.pop(0)
            hist.write_text(json.dumps([c.label for c,_ in prior]))
            hd=hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()
            q='B-original' if k==128 else 'S'
            row.update(k=k,phase=kind,tag=path.name,mode=int(mode),id_hash=hd,text_hash=hashlib.sha256(txt.encode()).hexdigest(),t0=start,
                       prefill_graphs=log.count('Prefill FP8 hot rows'), reuse=log.count('H13 resident'),verifies=log.count('H13 bitwise audit'),
                       verified138=all(f'H12 tree 138 rank {r} ' in log and f'H12 lex 138 rank {r} base 38 requested 1 active 1' in log for r in (0,1)),
                       qsa=[l[-98:] for l in log.splitlines() if 'H10 QSA setup' in l], arm=[l.strip().split()[-1] for l in log.splitlines() if 'H6 graph selected' in l])
            if kind=='audit':
                (path/'ids.json').write_text(json.dumps(ids))
            if kind!='clean':
                for rank in [0,1]:
                    until=time.monotonic()+2
                    while time.monotonic()<until:
                        t=json.loads(last(rank))
                        if t.get('name')==path.name:break
                        time.sleep(.015)
                    row[f'gpu{rank}']=t
            with (out/'results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            t=row.get('gpu0',{}).get('ms',{})
            print(path.name,row['cached'],row['generated'],hd[:10],row['reuse'],row['verifies'],*(round(row[key] or 0,3) for key in ['ttft_s','prefill_s','decode_tps','accepted_pct','window_ms']),*(round(t.get(e,0)-t.get(b,0),2) for e,b in [('prepared','before_prepare'),('handoff','last_chunk'),('first_id','last_chunk')]),row['verified138'],row['mismatch'],flush=True)
            assert row['verified138'] and row['draft_stage3'] and row['arm_L'] and row['usage_ok'] and row['prompt_ids_equal'] and row['stopped'] and not row['preemptions'] and row['mismatch']==0
            assert row['arm'] and set(row['arm'])=={'B' if k==128 else 'S'},row['arm']
            if kind=='verify':assert row['verifies']==4
            if row['cached']>0:
                key=job,row['cached']
                if refs.setdefault(key,hd)!=hd:print('DIFFERENCE',key,flush=True)
    (out/'done').touch()
if __name__=='__main__':main()
