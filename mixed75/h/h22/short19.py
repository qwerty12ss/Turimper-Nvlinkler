"""Paired warm real requests, one image. Only private 18769."""
import hashlib,struct,json,time,sys,secrets,os,gzip,ast,re,statistics as st
from pathlib import Path
import requests
E=Path.cwd()
sys.path[:0]=[str(E),str(Path(os.environ['X18'])/'src'),os.environ['T']]
H=Path(os.environ['L'])
assert E.name=='tp2-H22-d2-1217'
sys.path[:0]=[str(H.parent/'H11-tests/apc'),str(H.parent/'H12-short')]
import client as C, inputs as I
from jobs import extra
from inputs import Case,Data
C.ENG=E
C.BASE='http://127.0.0.1:18769'
from session14 import HEADER,read_key,issue,mac
from h22_bank import Bank
import transfer18 as wire
import h22_protocol as h22
identity=secrets.token_bytes(32)
banks={}
raw=Path((Path(os.environ['X18'])/'root').read_text().strip())
assert raw.parent==Path('/dev/shm') and raw.is_dir()
jobs=ast.literal_eval(next(n.value for n in ast.parse((H.parent/'H12-short/brief.py').read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='jobs'))
jobs.update(extra)
from tasks17 import jobs17
jobs.update(jobs17)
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
    cfg=dict(mode=2,variant=10,tail15=("check" if v==16 else v in (17,18)),repair15=v in (15,18),segments=v in (1,2,4,6,8,9,10,15,16,17,18),duo=v in (3,4,5,6),quick=v in (2,4,6,8,9,10,15,16,17,18),shadow=kind=='shadow',lab_session=hashlib.sha256((Path(os.environ['X18'])/f'salt{k}').read_bytes()).hexdigest(),fast_plan=os.getenv('FAST_PLAN')=='1',trace=kind in ('profile','timers'),verify=kind=='verify',name=path.name)
    if v>=7:
        if v==9:search=search.lower()
        if v in (10,15,16,17,18):search='V' if k>=256 else 'U'
        cfg['gdn14']=os.getenv('GDN14','')
        cfg.update(q14=os.environ.get('Q14','00'),hc14=json.loads(os.environ.get('HC14','0')),ple14=int(os.environ.get('PLE14','0')),duo=bool(int(os.environ.get('DUO14','0'))))
    if 'win' in kind:search='B' if k==128 else 'S'
    if kind.endswith('audit'):cfg['audit']=str(path)
    if kind=='sample':cfg['trace17']=str(path)
    if kind.startswith('live'):
        cfg['variant17']=kind[4]
        cfg['mask19']=int(kind[5:7])
    for f,val in {'policy12':138,'state/mode':'B','which6':search,'active7.json':json.dumps(dict(mode='L',meter=kind.endswith('profile19'),audit=kind.endswith('audit'),path=str(path))),'mode13':json.dumps(cfg),'job':path.name}.items():
        atomic(f,val)
def flags():
    assert not (E/'STOP').exists() and (E/'policy12').read_text()=='138'
    cfg=json.loads((E/'active7.json').read_text())
    assert cfg['mode']=='L'  and Path(cfg['path']).is_relative_to(raw)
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
    out=Path(os.environ['X18'])/'results'/name
    out.mkdir(exist_ok=False,parents=True)
    k=int(sys.argv[2])
    plan=sys.argv[3].split(',')
    data=data_at(k);C.memory()
    test=Case("fox","F",jobs["fox"])
    tok=I.mat.encoding()
    old=data.post; tokens=tok.encode_ordinary(old)
    length=len(tokens)
    for step in range(12):
        error=k*1024-len(data.render(test)[0])
        if not error:break
        length+=error
        data.post=tok.decode((tokens+tokens[:400])[:length],errors="ignore")
    assert len(data.render(test)[0])==k*1024
    saltfile=Path(os.environ['X18'])/f'salt{k}'
    if not saltfile.exists() or '--new' in sys.argv:saltfile.write_text(secrets.token_hex(24))
    salt=saltfile.read_text()
    seen=Keep();prior=[]
    if name=="time128":plan.insert(0,"0:warm:text")
    hist=Path(os.environ['X18'])/f'hist{k}.json'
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
            s.headers.pop(wire.HEADER,None)
            account=mac(identity,'h18/tokenizer','short',str(k),'a')
            s.headers[HEADER]=issue(read_key(),'short',account,s.headers['Authorization'],salt)
            mask=int(kind[5:7]) if kind.startswith('live') else 0
            ticket=None
            if 'carry' in kind:
                n=int(re.search(r'pool([0-9]+)',kind)[1]) if 'pool' in kind else 0
                group=(n,mask,kind.endswith('audit'),'win' in kind,tuple(re.findall(r'deep[0-9]+',kind)))
                if group not in banks:banks[group]=Bank(identity,'SP',experts=n)
                bank=banks[group]
                ticket=bank.begin('short',str(k),'a',s.headers['Authorization'],salt)
                s.headers.update(ticket.headers)
                match=re.search(r'deep([0-9]+)',kind)
                if match:
                    h22.offer(path,ticket.d2,int(match[1]),loss=os.getenv('H22_LOSS','soft'),rate=float(os.getenv('H22_RATE','1')),period=int(os.getenv('H22_PERIOD','32')),sample=os.getenv('H22_SAMPLE','0')=='1')
            if kind=='profile':(E/'profile15').touch()
            else:(E/'profile15').unlink(missing_ok=True)
            t0=C.flags();start=time.time()
            try:
                row=C.run_case(s,data,case,salt,prior,seen)
                if ticket:
                    fb=bank.finish(ticket,'stop' if row['stopped'] else 'failed',delivered=row['generated'] if mask&1 else None)
                    row.update(source18=ticket.source,updated18=fb!=ticket.initial)
                    print('H19 feedback',ticket.source,fb!=ticket.initial,flush=True)
            finally:
                if ticket and not ticket.closed:bank.finish(ticket,'error')
            log=C.peek(t0)
            for rank in [0,1]:
                assert f"H19 active {rank} {mask} " in log
                if 'pool' in kind:assert f'H20 size {rank} {n}' in log
            row.update(mask19=mask)
            row['encoder14']=re.findall(r'H14 encoder ([0-9]+) ([0-9]+) ([0-9.]+)',log);row['gdn14']=re.findall(r'H14 GDN ([0-9]+) ([0-9]+)',log);row['quick14']=log.count('H14 quick');row['repair15']=log.count('H15 repair')
            row['tail15']=re.findall(r'H15 tail (\d+) (\d+) (\d+) (\d+) (\d+) order (\w+)',log)
            if job=='fox' and int(mode)>=16 and row['cached']:
                print('QSA',row['tail15'],flush=True)
                assert len(row['tail15'])==2 and all(r[1]=='10' and r[2]=='0' for r in row['tail15'])
            ids,txt,_=seen.last
            if ticket:row['h22']=h22.accept(path,ids,'stop' if row['stopped'] else 'failed')
            if len(prior)>4:prior.pop(0)
            hist.write_text(json.dumps([c.label for c,_ in prior]))
            hd=hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()
            q='B-original' if k==128 else 'S'
            row.update(k=k,phase=kind,tag=path.name,mode=int(mode),id_hash=hd,text_hash=hashlib.sha256(txt.encode()).hexdigest(),t0=start,
                       prefill_graphs=log.count('Prefill FP8 hot rows'), reuse=log.count('H13 resident'),verifies=log.count('H13 bitwise audit'),
                       verified138=all(f'H12 tree 138 rank {r} ' in log and f'H12 lex 138 rank {r} base 38 requested 1 active 1' in log for r in (0,1)),
                       qsa=[l[-98:] for l in log.splitlines() if 'H10 QSA setup' in l], arm=[l.strip().split()[-1] for l in log.splitlines() if 'H6 graph selected' in l])
            assert len(ids)==row['generated'] and (row['answer_ok'] if job=='fox' else bool(txt.strip())),row['case']
            (path/'ids.json').write_text(json.dumps(ids))
            (path/'text').write_text(txt)
            assert len(row['encoder14'])==1 and row['encoder14'][0][0]=='1'
            if kind=='profile':
                import shutil
                for file in E.glob('*.pstats'):shutil.copyfile(file,out/file.name)
            if kind.endswith('audit'):
                (path/'ids.json').write_text(json.dumps(ids))
            if kind in ('profile','timers'):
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
            assert re.findall(r'H14 key (\w)',log)==[(('BS' if 'win' in kind else 'UV')[int(k>=256)])]*2
            if kind=='verify':assert row['verifies']==4
            if row['cached']>0:
                key=job,row['cached']
                if refs.setdefault(key,hd)!=hd:print('DIFFERENCE',key,flush=True)
    (out/'done').touch()
if __name__=='__main__':main()
