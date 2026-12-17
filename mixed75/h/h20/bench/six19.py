"""One continuous causal adapter sequence, independently repeated in each phase."""
from pathlib import Path
import os,sys
D=Path(os.environ['X18']);A=Path(os.environ['L']);T=Path(os.environ['T'])
Z=Path(os.environ['Z'])
assert Path.cwd()==Z and not (Z/'STOP').exists() and (D/'data/short-kl.csv').is_file()
sys.path[:0]=[str(Z),str(D),str(D/'src')]
from bank18 import Bank
import session14 as signer,transfer18,council
src=(A/'client15.py').read_text().replace("raw.name.startswith('tp2-audit15.')","raw.name.startswith('tp220.')")
src=src.replace("tp2-H15-audit-1216","tp2-H20-draft-1216").replace("18759","18769")
chosen=int(os.environ['H19_MASK'])
assert 0<=chosen<64
src=src.replace("    put('mode13',json.dumps(c))","    c['mask19']=chosen if arm=='H18' else 0\n    c['variant17']=3 if arm=='H18' else 0\n    put('mode13',json.dumps(c))")
src=src.replace("('H14','H15')","('H14','H15','H18')").replace("if arm=='H15':","if arm in ('H15','H18'):")
src=src.replace("    put('which6',graph)","    if arm=='H18':graph='S'\n    put('which6',graph)")
exec(compile(src,'client18.py','exec'),globals())
assert L==D and raw.parent==Path('/dev/shm')
src=(A/'six15.py').read_text().split('def compare(k,t):')[0].replace('from client15 import *','')
src=src.replace("R=L/'results'","R=raw/'final'")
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
            if phase!='paired':observed[phase]=(ticket.initial,feedback)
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
    if ticket:
        size=0 if phase=='paired' else int(os.environ['N20'])
        for rank in [0,1]:assert f"H20 size {rank} {size}" in log
    m['source']=ticket.source if ticket else 'off' ''')
src=src.replace("elif phase=='warm':","elif phase in ('warm','paired'):")
assert 'banks[phase].begin' in src and 'feedback=banks' in src
exec(compile(src,'final18.py','exec'),globals())
ident=secrets.token_bytes(32)
banks={mode:Bank(ident,'SP',experts=int(os.environ['N20'])) for mode in ('cold','warm','audit')}
banks['paired']=Bank(ident,'SP')
observed={}
def save(rows,fn):
    with (D/'data'/fn).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    rows=[];checks=[]
    for k in (256,512):
        for t in ('guide','print','scene'):
            salt=secrets.token_hex(24)
            observed.clear()
            pair=[('H18','paired'),('H18','warm')]
            if len(checks)%2:pair.reverse()
            for a,w in [('H18','cold'),*pair,('H15','audit'),('H18','audit')]:
                row=run(k,t,a,salt,w)
                row={f:row[f] for f in ('k','task','engine','phase','source','graph','prompt','image','generated','reasoning_tokens','cached','encoder_ms','hit','quick','repair','ttft_s','visible_stream','prefill_s','prefill_tps','decode_s','decode_tps','window_ms','accepted','proposed','accepted_pct','windows','wall_s','finish')}
                assert row.get('graph', 'S' if a=='H18' else 'V')==('S' if a=='H18' else 'V')
                row.update(engine='H20' if a=='H18' else a,mask19=chosen if a=='H18' else 0)
                if w=='paired':row.update(engine='H19',phase='warm')
                rows.append(row);save(rows,'six.csv')
                assert get(R/f'{a}-{k}-{t}-{w}/ids.json')==get(A/'results'/f'H15-{k}-{t}-warm'/'ids.json')
            assert len(observed)==3 and len(set(observed.values()))==1
            start,end=observed['warm']
            old,new=council.describe(start),council.describe(end)
            with (D/'data'/'long-activity.csv').open('a') as f:
                out=csv.writer(f,lineterminator='\n')
                if not f.tell():out.writerow(['k','task','windows','switches','replacements','leader'])
                out.writerow([k,t,new['seen']-old['seen'],new['switches']-old['switches'],new['replacements']-old['replacements'],new['leader']])
            tags=[f'{arm}-{k}-{t}-audit' for arm in ['H15','H18']]
            d=kl.compare(*tags)
            checks.append(d);save(checks,'six-kl.csv')
            print('KL',k,t,d['positions'],d['same_bits'],d['mean'],flush=True)
            assert d['same_bits']==d['positions']==d['n']==d['m']==d['common']==rows[-1]['generated'] and not d['max'] and not d['bad_argmax']
            for tag in tags:
                for i in (0,1):(raw/tag/f'{i}.raw').unlink()
    (D/'finished-six').touch()
if __name__=='__main__':main()
