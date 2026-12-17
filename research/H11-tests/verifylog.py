from pathlib import Path
import re,csv,json,os,sys,ast
base=Path(__file__).parent
lab=Path(os.environ['lab'])
def export(file,records):
    assert records
    with open(base/file,'w') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader();writer.writerows(records)
text=(Path(os.environ['ek'])/'engine.log').read_text(errors='replace')
msgs=['H11 BA K7 capture ba_first','H11 GDN carry shift4 gdn_forward','H11 QSA8 parallel tail captured','H11 QSA9 captured S','H11 fused scale 256','H11 router top8 K7 exact 1','H11 skip FP8 dummy prefill 4608','H11 QSA11 compact prefill active']
active=[dict(message=msg,count=text.count(msg)) for msg in msgs]
assert all(a['count']>=2 for a in active),active
export('activation.csv',active)
data=re.findall(r'H11 QSA11 rows,under,over,bad,prior_replay,compact_replay ([01]) (\[\d+[0-9, ]*\])',text)
assert len(data)==6,data
items=[]
for j,(gpu,nums) in enumerate(data):
    k=(512,128,256)[j//2]
    rows,u,o,b,prior,new=ast.literal_eval(nums)
    assert b==0 and u+o<=new<=prior<=rows and (rows>0)==(k>128)
    items.append(dict(k=k,gpu=3+int(gpu),rows=rows,under=u,over=o,bad=b,prior_replay=prior,compact_replay=new))
for k in (128,256,512):
    subset=[r for r in items if r['k']==k]
    assert len(subset)==2 and {r['gpu'] for r in subset}=={3,4}
    n,u,o,b,p,c=[sum(x[f] for x in subset) for f in ('rows','under','over','bad','prior_replay','compact_replay')]
    print(k,n,u+o,p,c,round(100*(1-c/p),3) if p else '-')
export('qsa-live.csv',items)
if 'far' not in sys.argv:sys.exit()
txt=(lab/'H11F.log').read_text(errors='replace')
if (lab/"F-extra.log").exists():txt+="\n"+(lab/"F-extra.log").read_text(errors="replace")
records=[]
for part in re.split(r'\n(?=\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-])','\n'+txt):
    trials=re.findall(r'^VERIFIED (\S+)/(\d+)-(\w+)/(\w+) [BS] cached (\d+) (\d+)',part,re.M)
    if not trials:continue
    selector=re.findall(r'H11 active selector (\w+) (base|trained)',part)
    status=re.findall(r'H11 far status \[mode,prompt,layers,steps,stored,selected,empty,tokens\] (\[[0-9, ]+\])',part)
    # The final batch was interrupted during a separate logit audit. Read the
    # already completed speed run's two rank records from the server directly.
    if trials==[('F1','512','guide','cold3','0','2693')] and not selector and not status:
        engine=(Path(os.environ['ef'])/'engine.log').read_text(errors='replace')
        matches=[s for s in engine.split('POST /v1/chat/completions') if s.count('H11 far mode 1 prompt 524288 apc 0')==2 and s.count('H11 far status ')==2]
        assert len(matches)==1
        selector=re.findall(r'H11 active selector (\w+) (base|trained)',matches[0])
        status=re.findall(r'H11 far status \[mode,prompt,layers,steps,stored,selected,empty,tokens\] (\[[0-9, ]+\])',matches[0])
    assert len(status)==2*len(trials)==len(selector),(trials,selector,status)
    for i,(tag,k,t,r,hit,gen) in enumerate(trials):
        a,b=[ast.literal_eval(x) for x in status[2*i:2*i+2]]
        assert a==b,(a,b)
        assert selector[2*i]==selector[2*i+1]
        sha,kind=selector[2*i]
        assert sha==('0cf8307b8218de47' if tag=='R4' else '5871879576c79b87')
        mode,n,layers,steps,stored,selected,empty,tokens=a
        assert mode==dict(F0=0,F1=1,F2=2,F4=5,R4=0)[tag] and n==int(k)*1024
        if mode:
            assert steps>0 and int(hit)==0 and stored>0 and selected>0
            assert selected<=(16 if mode==2 else 4 if mode==5 else 8)*steps and tokens==32*selected
        else: assert selected==0
        records.append(dict(tag=tag,k=k,t=t,trial=r,gen=gen,hit=hit,mode=mode,n=n,selector=sha,kind=kind,layers=layers,steps=steps,stored=stored,selected=selected,empty=empty,tokens=tokens,pages_per_step=selected/steps if steps else 0))
export('draft-live.csv',records)
print("Validated",len(records),"paired rank statuses")
