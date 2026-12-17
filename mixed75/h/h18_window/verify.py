"""Recompute the acceptance gate from non-private CSV evidence. No CUDA or model files."""
import csv,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
def read(p):
    with (D/p).open() as f:return list(csv.DictReader(f))
def total(rs,k):return sum(float(r[k]) for r in rs)
def period(rs):return 1000*total(rs,'decode_s')/total(rs,'windows')
def exact(r):
    assert int(r['n'])>0 and r['same_bits']==r['n']==r['m']==r['common']==r['positions']
    assert all(float(r[x])==0 for x in ('bad_argmax','changed_ids','changed_logits','max_abs','mean','max','p95'))
def main():
    if not __debug__:raise SystemExit('Run verification without -O')
    for line in (D/'SHA256SUMS').read_text().splitlines():
        sig,name=line.split('  ',1)
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==sig,name
    profiles=read('data/selected-profile.csv')
    assert len(profiles)==20 and {r['gpu'] for r in profiles}=={'3','4'}
    assert {r['mode'] for r in profiles}=={'s24','s29','base','h13','down','local6'}
    for k,c in [(128,129024),(256,260352),(512,523008)]:
        short=read(f'data/t{k}.csv')
        assert len(short)==10 and short[0]['cached']=='0'
        assert len({x['id_hash'] for x in short})==1
        assert all(int(x['cached'])==c and x['image_tokens']=='1024' for x in short[1:])
        audit=read(f'data/t{k}-kl.csv')
        assert len(audit)==2
        for r in audit:exact(r)
    rows=read('data/six.csv')
    old=read('../h15/data/requests.csv')
    checks=read('data/six-kl.csv')
    assert len(rows)==30 and len(checks)==6
    quality=read('data/quality.csv')
    assert len(quality)==6
    assert all(r['identical']=='True' and r['triple_block']=='False' for r in quality)
    assert sum(int(r['tokens']) for r in quality)==47229
    base=[];win=[];history=[]
    for k,c in [(256,260352),(512,523008)]:
        for t in ['guide','print','scene']:
            def group(rs):return [r for r in rs if r['k']==str(k) and r['task']==t]
            g=group(rows)
            assert [(r['engine'],r['phase']) for r in g]==[('Win','cold'),('H15','warm'),('Win','warm'),('H15','audit'),('Win','audit')]
            ref=next(r for r in group(old) if r['engine']=='H15' and r['phase']=='warm')
            cold,a,b,_,_=g
            for key in ('windows','generated','accepted','proposed','reasoning_tokens'):
                assert all(float(r[key])==float(ref[key]) for r in g), (key,t,k)
            for i,r in enumerate(g):
                assert int(r['prompt'])==k*1024 and r['image']=='1024' and r['finish']=='stop'
                assert r['enabled']=='1' and int(r['cached'])==(c if i else 0)
                assert r['graph']==('S' if r['engine']=='Win' else 'V')
                assert int(r['hit'])>0 if i else r['hit']=='0'
                assert math.isclose(period([r]),float(r['window_ms']),rel_tol=.01)
            check=next(r for r in checks if r['variant']==f'Win-{k}-{t}-audit')
            assert check['ref']==f'H15-{k}-{t}-audit' and check['n']==b['generated']
            exact(check)
            assert period([b])<=.95*period([a])
            assert float(b['wall_s'])<float(a['wall_s'])
            base.append(a);win.append(b);history.append(ref)
            print(k,t,round(period([a]),4),round(period([b]),4),round(100*(1-period([b])/period([a])),3))
    assert total(win,'windows')==14864 and total(win,'generated')==47229
    for name,r in [('paired',base),('H15',history)]:
        print(name,'window reduction %',100*(1-period(win)/period(r)),'decode speedup %',100*(total(r,'decode_s')/total(win,'decode_s')-1))
        assert period(win)<=.95*period(r)
    print('full vocabulary positions',sum(int(r['n']) for r in checks))
if __name__=='__main__':main()
