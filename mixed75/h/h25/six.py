"""One continuous causal adapter sequence, independently repeated in each phase."""
from pathlib import Path
import os,sys
D=Path(os.environ['X18']);A=Path(os.environ['L']);T=Path(os.environ['T'])
Z=Path(os.environ['Z'])
assert Path.cwd()==Z and not (Z/'STOP').exists()
sys.path[:0]=[str(Z),str(D),str(D/'src')]
from bank18 import Bank
import session14 as signer,transfer18
src=(A/'client15.py').read_text().replace("raw.name.startswith('tp2-audit15.')","raw.name.startswith('tp225.')")
src=src.replace("tp2-H15-audit-1216","tp2-H25-1217").replace("18759","18825")
chosen=int(os.environ['H19_MASK'])
assert 0<=chosen<64
src=src.replace("    put('mode13',json.dumps(c))","    c.update(prefill17=3,pp20=18171) if arm=='H18' else None\n    c['mask19']=chosen if arm=='H18' else 0\n    c['variant17']=3 if arm=='H18' else 0\n    put('mode13',json.dumps(c))")
src=src.replace("('H14','H15')","('H14','H15','H18')").replace("if arm=='H15':","if arm in ('H15','H18'):")
src=src.replace("    put('which6',graph)","    if arm=='H18':graph='V'\n    put('which6',graph)")
exec(compile(src,'client18.py','exec'),globals())
assert L==D and raw.parent==Path('/dev/shm')
src=(A/'six15.py').read_text().split('def compare(k,t):')[0].replace('from client15 import *','')
src=src.replace("R=L/'results'","R=D/'results'")
src=src.replace("if arm=='H15' and phase!='cold':","if arm in ('H15','H18') and phase!='cold':")
src=src.replace("    if sign:s.headers[HEADER]=issue(key,'benchmark',f'{k}.{t}',auth,salt)","""    ticket=None
    s.headers.pop(transfer18.HEADER,None)
    if arm=='H18':
        ticket=banks[phase].begin('benchmark','suite',str(k),auth,salt)
        s.headers.update(ticket.headers)
    elif sign:
        account=signer.mac(ident,'h18/tokenizer','benchmark','suite',str(k))
        s.headers[HEADER]=issue(key,'benchmark',account,auth,salt)""")
src=src.replace('    bench.measure(s,BASE,out,k,t,546816)',"""    try:
        bench.measure(s,BASE,out,k,t,546816)
        if ticket:
            result=get(out/(t+'.json'))
            feedback=banks[phase].finish(ticket,result['finish'],delivered=result['generated'] if chosen&1 else None)
            assert feedback!=ticket.initial
            observed[phase]=(ticket.initial,feedback)
    finally:
        if ticket and not ticket.closed:banks[phase].finish(ticket,'error')""")
src=src.replace('    m=logs(pos,graph)','''    m=logs(pos,graph)
    with (E/'engine.log').open('rb') as f:
        f.seek(pos)
        log=f.read().decode(errors='replace')
    mask=re.findall(r'H17 direct ([01]) ([0-3])',log)
    assert sorted(mask)==[(str(i),'3' if arm=='H18' else '0') for i in [0,1]],mask
    assert log.count('H18 written')==2*bool(ticket)
    for rank in [0,1]:assert f"H19 active {rank} {chosen if ticket else 0} " in log
    m['source']=ticket.source if ticket else 'off' ''')
assert 'banks[phase].begin' in src and 'feedback=banks' in src
exec(compile(src,'final18.py','exec'),globals())
ident=secrets.token_bytes(32)
banks={mode:Bank(ident,'SP') for mode in ('cold','warm','audit')}
observed={}
def save(rows,fn):
    with (D/'data'/fn).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
    rows=[]
    for k in (256,512):
        for t in ('guide','print','scene'):
            salt=secrets.token_hex(24)
            observed.clear()
            for phase in ('cold','warm'):
                row=run(k,t,'H18',salt,phase)
                out=R/f'H18-{k}-{t}-{phase}'
                ref=A/'results'/f'H15-{k}-{t}-warm'
                assert get(out/'ids.json')==get(ref/'ids.json')
                assert (out/(t+'.txt')).read_bytes()==(ref/(t+'.txt')).read_bytes()
                assert row['graph']=='V'
                row.update(engine='H25',mask19=chosen,pp20=18171,exact_ids=True,exact_text=True)
                rows.append(row);save(rows,'six.csv')
            assert observed['cold']==observed['warm']
    (D/'finished-six').touch()
if __name__=='__main__':main()
