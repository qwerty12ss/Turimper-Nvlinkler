"""Run from the private engine directory, test on port 18753."""
from pathlib import Path
import sys,os,time,json,requests,hashlib,uuid,inspect
lab=Path.cwd()
top=Path(os.environ['x'])
results=top/'results'
here=lab.parent/"tp2-long-1213"
sys.path.insert(0,str(here))
r=lab.parent/'weicj-fp8-repeat-tp2-20261211'
night=lab.parent/'weicj-fp8-night-tp2-20261211'
sys.path.insert(0,str(r))
import drive as bench
from tasks import extra
bench.studio_tasks.update(extra)
base='http://127.0.0.1:18753'
s=requests.Session();s.trust_env=False
s.headers['Authorization']='Bearer '+(lab/'state/key').read_text()
fn=inspect.getsource(bench.measure)
fn=fn.replace("req['cache_salt']='dec13-'+out.name+'-'+str(k)","req['cache_salt']=salt")
fn=fn.replace(' assert details[\'cached_tokens\']==0 and not d.get(\'prefix_cache_hits_total\') and not d.get(\'num_preemptions_total\')'," assert not d.get('num_preemptions_total')")
fn=fn.replace(" msg=messages(bits.decode(),t,url)"," msg=messages(bits.decode(),t,url)\n  if followup:msg.extend([{'role':'assistant','content':previous},{'role':'user','content':'Укажи одной строкой только имя созданного файла с путём, без пояснений.'}])")
fn=fn.replace(' if t!=\'warm\':',' if not followup and t!=\'warm\':')
assert 'cache_salt\']=salt' in fn and 'if not followup' in fn and 'assert details[' not in fn
exec(fn,vars(bench))
shm=Path((Path(os.getenv('lab7'))/'private_path').read_text().strip())
def read(p):return json.loads(p.read_text())
prefix=uuid.uuid4().hex

def trial(tag,k,t,i,kind):
 mode='S' if k>= (512 if tag=='H9' else 256) else 'B'
 arm='L'
 audit=kind=='audit'
 bench.root=here/'data' if t in extra else night if k==128 else r
 bench.salt='p73-'+prefix+'-'+str(k)+'-'+t
 if tag=='F1' and audit:bench.salt+='-audit'
 bench.followup=False
 if tag=='H11K':(lab/'h11qsa.json').write_text(json.dumps(dict(min_width=49152,audit=(i==3 and not audit))))
 folder=f'{tag}/{k}-{t}/{kind}{i}'
 target=Path(os.environ['lab7'])/'results'/folder
 if (target/'verified.json').is_file():return read(target/'verified.json')
 target.mkdir(exist_ok=True,parents=True)
 z=shm/folder
 z.mkdir(parents=True,mode=0o700,exist_ok=True)
 assert not any(z.iterdir()),z
 (lab/'draft_mode').write_text('0' if tag=='H9' else '3')
 (lab/'draft_diag').write_text('0')
 (lab/'active7.json').write_text(json.dumps(dict(path=str(z),mode=arm,meter=False,audit=audit)))
 (lab/'which6').write_text(mode)
 (lab/'audit_path').write_text('')
 logfolder=folder.replace('A2/','TRACE/') if audit else folder
 (lab/'job').write_text(t+'-'+logfolder.replace('/','_'))
 (lab/'ceiling').write_text('32')
 (lab/'state/mode').write_text('B')
 pos=Path('engine.log').stat().st_size
 print('TRIAL',folder,mode,kind,flush=True)
 bench.measure(s,base,target,k,t,int((lab/'limit').read_text()))
 time.sleep(1.4)
 with open('engine.log','rb') as f:
    f.seek(pos)
    lines=f.read().decode(errors='replace').splitlines()
 msgs=[l.strip() for l in lines if 'SM75 H finished' in l]
 arms=[l.strip().split()[-1] for l in lines if 'H6 graph selected' in l]
 assert msgs and all(x.endswith('mismatch 0') for x in msgs),msgs[-1:]
 assert arms and set(arms)=={mode},arms

 b=read(target/(t+'.json'))
 cached=b['usage']['prompt_tokens_details']['cached_tokens']
 if kind=='cold':assert cached==0
 if k>=256:
    a=read(r/f'B{k}_{t}_1'/(t+'.json'))
    assert all(a[u]==b[u] for u in ('request_sha256','image_sha256','input_sha256'))
 assert b['image']==1024 and b['prompt']==k*1024 and b['request_limit'] is None
 hb=(target/(t+'.hashes')).read_bytes()
 assert len(hb)==16*b['generated']
 if audit:
    for rank in [0,1]:assert (z/f'{rank}.raw').stat().st_size>0
 active=[l.split('H7 active ')[-1].split()[0] for l in lines if 'H7 active ' in l]
 assert active and set(active)=={arm},active
 if tag!='H9':
    dra=[l for l in lines if 'H10 draft stage 3 diag 0 fit 89dc8bfe0aef4b19' in l]
    qsa=[l for l in lines if 'H10 QSA setup' in l and ('peerhist' if mode=='S' else 'B-original') in l]
    assert len(dra)>=2 and len(qsa)>=2,(dra,qsa)
 m=dict(k=k,arm=arm,mode=mode,task=t,kind=kind,cached=cached,generated=b['generated'],audit=audit,graph=msgs[-1],tag=tag,rep=i)
 (target/'verified.json').write_text(json.dumps(m))
 print('VERIFIED',folder,mode,'cached',cached,b['generated'],flush=True)
 return m
if __name__=='__main__':
 tag,k,t,i=sys.argv[1:];k=int(k);i=int(i)
 trial(tag,k,t,i,'cold')
 if i==3:trial(tag,k,t,i,'audit')
