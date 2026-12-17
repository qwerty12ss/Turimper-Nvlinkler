"""Frozen archival controls. Exact H18 and same-process variant. No output limits."""
from pathlib import Path
import os,json,sys
D=Path(os.environ['U']);A=Path(os.environ['L'])
Z=Path(os.environ['Z'])
assert Path.cwd()==Z and not (Z/'STOP').exists() and Z.name=='tp2-window20-nv-1216'
sys.path[:0]=[str(Z),str(D/'lab')]
src=(A/'client15.py').read_text().replace("raw.name.startswith('tp2-audit15.')","raw.name.startswith('win20nv.')")
src=src.replace('tp2-H15-audit-1216','tp2-window20-nv-1216').replace('18759','18789').replace('L=Path(__file__).resolve().parent','L=D')
src=src.replace("    put('which6',graph)","    graph=sys.argv[1] if arm=='Win' else 'S'\n    put('which6',graph)")
src=src.replace("('H14','H15')","('H14','H15','Win')").replace("if arm=='H15':","if arm in ('H15','Win'):")
exec(compile(src,'client18.py','exec'),globals())
assert L==D and raw.parent==Path('/dev/shm')
src=(A/'six15.py').read_text().split('def compare(k,t):')[0].replace('from client15 import *','')
src=src.replace("R=L/'results'","R=raw/'final'").replace("if arm=='H15' and phase","if arm in ('H15','Win') and phase")
exec(compile(src,'final18.py','exec'),globals())
def save(rows,fn):
    with (D/'data'/fn).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    rows=[];checks=[]
    assert sys.argv[1] in ('s','V')
    for k in (256,512):
        for t in ('guide','print','scene'):
            salt=secrets.token_hex(24)
            for a,w in [('Win','cold'),('H15','warm'),('Win','warm'),('H15','audit'),('Win','audit')]:
                row=run(k,t,a,salt,w)
                row={f:row[f] for f in ('k','task','engine','phase','graph','prompt','image','generated','reasoning_tokens','cached','enabled','hit','quick','encoder_ms','repair','ttft_s','visible_stream','prefill_s','prefill_tps','decode_s','decode_tps','window_ms','accepted','proposed','accepted_pct','windows','wall_s','finish')}
                rows.append(row);save([dict(x,engine='H18' if x['engine']=='H15' else 'candidate') for x in rows],'six.csv')
                assert ids(row)==get(A/'results'/f'H15-{k}-{t}-warm'/'ids.json')
            assert len({(r['accepted'],r['windows'],r['proposed']) for r in rows[-5:]})==1
            tags=[f'{arm}-{k}-{t}-audit' for arm in ['H15','Win']]
            d=kl.compare(*tags)
            checks.append(d);save(checks,'six-kl.csv')
            print('KL',k,t,d['positions'],d['same_bits'],d['mean'],flush=True)
            assert d['same_bits']==d['positions']==d['n']==d['m']==d['common']==rows[-1]['generated'] and not d['max'] and not d['bad_argmax']
            for tag in tags:
                for i in (0,1):(raw/tag/f'{i}.raw').unlink()
    (D/'finished-six').touch()
if __name__=='__main__':main()
