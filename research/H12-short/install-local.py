from pathlib import Path
import csv,statistics as st,sys,os,re,shutil
src=Path(__file__).parent.resolve()
dst=Path(sys.argv[1]).resolve()
assert dst.parent==Path(os.environ['p']) and (dst/'STOP').exists() and re.fullmatch('tp2-H12-round[0-9]+-engine-1216',dst.name)
def patch(f,old,new):
    p=dst/f
    assert p.resolve()==p and p.stat().st_nlink==1
    s=p.read_text()
    assert s.count(old)==1
    t=s.replace(old,new)
    compile(t,str(p),'exec')
    p.with_suffix('.orig12').write_text(s)
    p.write_text(t)
for i in [0,1]:
    raw=list(csv.DictReader(open(src/f'hc/first-{i}.csv')))
    for phase in ['finish','full']:
        s=[float(r['saved']) for r in raw if r['phase']==phase and int(r['k'])==2 and int(r['bitdiff'])==0]
        print('HC',i,phase,len(s),st.median(s),sum(x>0 for x in s))
        assert len(s)==21 and st.median(s)>.15 and sum(x>0 for x in s)>=16
records=list(csv.DictReader(open(src/'qsa/pairs.csv')))
checked=[r for r in records if r['run']=='verify' and r['variant']=='19']
assert len(checked)==6 and all(int(row['wins'])>=30 and float(row['saving'])>25 for row in checked)
shutil.copy(src/'hc/finish.so',dst/'hc12.so')
shutil.copy(src/'qsa/qsa12.so',dst/'qsa12.so')
patch('hcfast.py','def finish(p,audit=False):','''new12=C.CDLL(str(Path(__file__).with_name('hc12.so')))
new12.finish12.argtypes=[P,P,P,I,I,P]
hc12on=False
def finish(p,audit=False):''')
patch('hcfast.py','    check(lib.finishdn(ptr(p),ptr(low),ptr(inj),ptr(raw),n,s,stream()))','''    global hc12on
    if not audit and s==8 and n in (256,272):
        if not hc12on: print('H12 HC finish 2',flush=True);hc12on=True
        check(new12.finish12(ptr(p),ptr(low),ptr(inj),n,2,stream()))
    else:check(lib.finishdn(ptr(p),ptr(low),ptr(inj),ptr(raw),n,s,stream()))''')
patch('h11qsa.py',"tail=bind(here/'tail11.so','run11',8,7)","tail=bind(here/'tail11.so','run11',8,7)\ntwelve=bind(here/'qsa12.so','run12',8,8)\nseen12=set()")
patch('h11qsa.py',"    issue(tail,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order)",'''    if order==0 and page==576:
        if r not in seen12:print("H12 QSA 19",r,flush=True);seen12.add(r)
        issue(twelve,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order,19)
    else:issue(tail,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order)''')
