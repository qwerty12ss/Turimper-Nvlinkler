"""One continuous causal adapter sequence, independently repeated in each phase."""
from pathlib import Path
import os,sys
D=Path(os.environ['X18']);A=Path(os.environ['L']);T=Path(os.environ['T'])
Z=Path(os.environ['Z'])
assert Path.cwd()==Z and not (Z/'STOP').exists() and (D/'data/short-kl.csv').is_file()
sys.path[:0]=[str(Z),str(D),str(D/'src')]
from h22_bank import Bank
import session14 as signer,transfer18,council,h22_protocol as h22
src=(A/'client15.py').read_text().replace("raw.name.startswith('tp2-audit15.')","raw.name.startswith('tp222.')")
src=src.replace("tp2-H15-audit-1216","tp2-H22-d2-1217").replace("18759","18769")
src=src.replace('path=str(audit or raw)',"path=str(audit or raw/'final'/tag)")
chosen=int(os.environ['H19_MASK'])
variants={'main':(int(os.getenv('H22_BITS','511')),os.getenv('H22_LOSS','edge'),float(os.getenv('H22_RATE','.5'))),
          'fast':(1,'soft',1.)}
def flavor(phase):return 'fast' if phase in ('fast','fastcheck') else 'main'
assert 0<=chosen<64
src=src.replace("    put('mode13',json.dumps(c))","    c['mask19']=chosen if arm=='H18' else 0\n    c['variant17']=3 if arm=='H18' else 0\n    put('mode13',json.dumps(c))")
src=src.replace("('H14','H15')","('H14','H15','H18')").replace("if arm=='H15':","if arm in ('H15','H18'):")
src=src.replace("    put('which6',graph)","    if arm=='H18':graph='S'\n    put('which6',graph)")
exec(compile(src,'client18.py','exec'),globals())
assert L==D and raw.parent==Path('/dev/shm')
src=(A/'six15.py').read_text().split('def compare(k,t):')[0].replace('from client15 import *','')
src=src.replace("R=L/'results'","R=raw/'final'")
src=src.replace("    audit=phase=='audit'", "    audit=phase in ('audit','fastcheck')")
src=src.replace("if arm=='H15' and phase!='cold':","if arm in ('H15','H18') and phase!='cold':")
src=src.replace("    if sign:s.headers[HEADER]=issue(key,'benchmark',f'{k}.{t}',auth,salt)","""    ticket=None
    s.headers.pop(transfer18.HEADER,None)
    if arm=='H18':
        ticket=banks[phase].begin('benchmark','suite',str(k),auth,salt)
        s.headers.update(ticket.headers)
        if phase!='paired':
            from types import SimpleNamespace
            scope22=SimpleNamespace(nonce=ticket.nonce,project=signer.mac(ident,'h22/history',phase,ticket.d2.project),session=ticket.session,generation=ticket.d2.generation)
            b,func,lr=variants[flavor(phase)]
            h22.offer(z if audit else out,scope22,b,loss=func,period=128,rate=lr,defer=True)
    elif sign:
        account=signer.mac(ident,'h18/tokenizer','benchmark','suite',str(k))
        s.headers[HEADER]=issue(key,'benchmark',account,auth,salt)""")
src=src.replace('    bench.measure(s,BASE,out,k,t,546816)',"""    try:
        bench.measure(s,BASE,out,k,t,546816)
        finish_clock=time.monotonic()
        if ticket:
            result=get(out/(t+'.json'))
            feedback=banks[phase].finish(ticket,result['finish'],delivered=result['generated'] if chosen&1 else None)
            assert feedback!=ticket.initial
            if phase!='paired':
                observed[phase]=(ticket.initial,feedback)
                emitted=get(out/'ids.json')
                data=h22.accept(z if audit else out,emitted,result['finish'])
                meta=h22.accept(z if audit else out,emitted,result['finish'],drain=True)
                meta['ack_ms']=data['ack_ms']
                store(out/'training.json',meta)
        drain_ms=1000*(time.monotonic()-finish_clock)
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
    m['drain_ms']=drain_ms
    m['source']=ticket.source if ticket else 'off' ''')
src=src.replace("elif phase=='warm':","elif phase in ('warm','paired','fast'):")
assert 'banks[phase].begin' in src and 'feedback=banks' in src
assert 'h22.offer(' in src and 'h22.accept(' in src
exec(compile(src,'final18.py','exec'),globals())
ident=secrets.token_bytes(32)
banks={mode:Bank(ident,'SP',experts=int(os.environ['N20'])) for mode in ('cold','warm','audit','fast','fastcheck')}
banks['paired']=Bank(ident,'SP')
observed={}
def save(rows,fn):
    with (D/'data'/fn).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)

COLUMNS='k task engine phase source graph prompt image generated reasoning_tokens cached encoder_ms hit quick repair ttft_s visible_stream prefill_s prefill_tps decode_s decode_tps window_ms accepted proposed accepted_pct windows wall_s finish drain_ms'.split()
def main():
    rows=[];checks=[]
    schedule=[('H15','warm'),('H18','paired'),('H18','fast'),('H18','warm')]
    print('H22 measured',variants,flush=True)
    for k in (256,512):
        for t in ('guide','print','scene'):
            salt=secrets.token_hex(24)
            observed.clear()
            index=len(checks)//2
            start=index%4
            pair=schedule[start:]+schedule[:start]
            if index>=4:pair.reverse()
            def call(a,w):
                r=run(k,t,a,salt,w)
                row={f:r[f] for f in COLUMNS}
                assert row['graph']==('S' if a=='H18' else 'V')
                row.update(engine='H22' if a=='H18' else a,mask19=chosen if a=='H18' else 0)
                if w=='paired':row.update(engine='H19',phase='warm')
                elif w in ('fast','fastcheck'):row.update(engine='H22P',phase='audit' if w=='fastcheck' else 'warm')
                rows.append(row);save(rows,'six.csv')
                assert get(R/f'{a}-{k}-{t}-{w}/ids.json')==get(A/'results'/f'H15-{k}-{t}-warm'/'ids.json')
                return row
            call('H18','cold')
            group=[call(*item)for item in pair]
            assert len({r['cached']for r in group})==1 and min(r['cached']for r in group)>0
            call('H15','audit')
            control=f'H15-{k}-{t}-audit'
            for test in ('audit','fastcheck'):
                row=call('H18',test)
                tag=f'H18-{k}-{t}-{test}'
                d=kl.compare(control,tag)
                checks.append(d);save(checks,'six-kl.csv')
                print('KL',k,t,test,d['positions'],d['same_bits'],d['mean'],flush=True)
                assert d['same_bits']==d['positions']==d['n']==d['m']==d['common']==row['generated'] and not d['max'] and not d['bad_argmax']
                for i in (0,1):(raw/tag/f'{i}.raw').unlink()
            for i in (0,1):(raw/control/f'{i}.raw').unlink()
            for phases in [('cold','warm','audit'),('fast','fastcheck')]:
                assert len(set(observed[w]for w in phases))==1
                details=[get(R/f'H18-{k}-{t}-{phase}/training.json') for phase in phases]
                keys=['trained_windows','packets','steps','tokens','publishes','skips','norm_err','teacher_hits','rms','source','modified']
                assert all(all(item[x]==details[0][x] for x in keys)for item in details)
                assert all(not d['skips'] and d['trained_windows']==d['windows']-2 and d['source']==('empty' if index==0 else 'project' if index==3 else 'session')for d in details)
                with (D/'data'/'long-activity.jsonl').open('a') as f:
                    f.write(json.dumps(dict(k=k,task=t,arm=flavor(phases[0]),runs=details))+'\n')
            print('PAIR OK',k,t,flush=True)
    (D/'finished-six').touch()
if __name__=='__main__':main()
