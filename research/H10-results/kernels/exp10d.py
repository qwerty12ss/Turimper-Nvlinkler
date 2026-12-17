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
def trial(k,mode,which,folder,kind,arm,meter,audit):
 t='jsonedit' if k!=256 else 'diffedit'
 if which=='guide':t='guide'
 if which=='extras':t='art' if k==128 else 'print'
 bench.root=here/'data' if t in extra else night if t=='art' else r
 if k==128 and t=='guide':bench.root=top/'inputs'
 ref=results/'A'/((which if which in ('guide','extras') else 'kl')+str(k))
 bench.salt='lab7-'+prefix+'-'+str(k)+'-'+which
 bench.followup=kind=='next'
 bench.previous=(ref/(t+'.txt')).read_text()
 target=Path(os.environ['lab7'])/'results'/folder
 if (target/'verified.json').is_file():return read(target/'verified.json')
 target.mkdir(exist_ok=True,parents=True)
 z=shm/folder
 z.mkdir(parents=True,mode=0o700,exist_ok=True)
 assert not any(z.iterdir()),z
 (lab/'active7.json').write_text(json.dumps(dict(path=str(z),mode=arm,meter=meter,audit=audit)))
 (lab/'which6').write_text(mode)
 (lab/'audit_path').write_text('')
 (lab/'job').write_text(t+'-'+folder.replace('/','_'))
 (lab/'ceiling').write_text('32')
 (lab/'state/mode').write_text('B')
 probe = (audit or folder.startswith('coldFit') or folder.startswith('coldDiag')) and (lab/'draft_mode').is_file()
 (lab/'draft_diag').write_text('1' if probe else '0')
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
 a=read(ref/(t+'.json'));b=read(target/(t+'.json'))
 cached=b['usage']['prompt_tokens_details']['cached_tokens']
 if kind=='cold':assert cached==0
 if not bench.followup:assert all(a[i]==b[i] for i in ('request_sha256','image_sha256','input_sha256'))
 ha,hb=[(d/(t+'.hashes')).read_bytes() for d in (ref,target)]
 assert len(hb)==16*b['generated']
 matched=(ha==hb) if not bench.followup else None
 if audit:
    for rank in [0,1]:assert (z/f'{rank}.raw').stat().st_size>0
 first=next((i//16 for i in range(0,min(len(ha),len(hb)),16) if ha[i:i+16]!=hb[i:i+16]),min(len(ha),len(hb))//16)
 active=[l.split('H7 active ')[-1].split()[0] for l in lines if 'H7 active ' in l]
 assert active and set(active)=={arm},active
 if meter:
    for rank in [0,1]:assert (z/f'times{rank}.npy').stat().st_size>0
 m=dict(k=k,arm=arm,which=which,meter=meter,mode=mode,task=t,kind=kind,cached=cached,match=matched,common=first,generated=b['generated'],audit=audit,graph=msgs[-1])
 if arm=='L':
    import re
    cnts=dict((int(r),int(n)) for l in lines for r,n in re.findall(r'H7 promoted (\d+) (\d+)',l))
    m['copies']=[cnts.get(i,-1) for i in [0,1]]
    print('PROMOTED',folder,m['copies'],flush=True)
 if probe:
    for rank in [0,1]:
        assert (z/f'draft{rank}.json').exists()
        diag=read(z/f'draft{rank}.json')
        assert diag['mode']==int((lab/'draft_mode').read_text())
        assert not diag['inconsistent_accepted']
        (target/f'draft{rank}.json').write_text(json.dumps(diag))
    assert (z/'draft_fit.npy').exists()
    if folder.startswith('coldFit'):
        import shutil
        shutil.copyfile(z/'draft_fit.npy',Path(os.environ['lab7'])/'draft'/f'{k}-{t}.npy')
 (target/'verified.json').write_text(json.dumps(m))
 (lab/'audit_path').write_text('')
 print('RESULT',folder,'ID',matched,'cached',cached,'common',first,flush=True)
 return m

if __name__=='__main__':
 for action in sys.argv[1:]:
    arg,which,calls=action.split('-')
    k=int(arg)
    mode='S' if k==512 else 'B'
    for pair in calls.split(','):
        test=pair[0];arm=pair[1];i=pair[2:]
        name={'c':'cold','m':'meter','a':'audit','w':'apc'}[test]
        saved=(lab/'draft_mode').read_text()
        if i=='D0':(lab/'draft_mode').write_text('0')
        trial(k,mode,which,f'{name}{i}/{k}-{which}-{arm}',name,arm,test=='m',test=='a')
        if i=='D0':
            for route in ('B','S'):
                trial(k,route,which,f'apcP{route}/{k}-{which}-{arm}','apc',arm,False,False)
            (lab/'draft_mode').write_text(saved)
 print('BATCH DONE')
