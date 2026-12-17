from tree import *
import hashlib
def main():
    ctrl=list(csv.DictReader(open('control.csv')))
    assert len(baseline)==len(ctrl)==6
    assert sum(int(x['tokens']) for x in ctrl)==47229
    assert sum(int(x['windows']) for x in ctrl)==14864
    assert all(v=='True' for x in ctrl for k,v in x.items() if k.startswith('same'))
    for i in [0,1]:
        assert np.array_equal(np.load(raw/f'windows{i}.npz')['logical'], np.load(ROOT/'T16-512-scene'/f'r{i}.npz')['experts'])
    for s in baseline:
        m=read(s)
        assert np.flatnonzero(m['gold']==248069).tolist()==[int(s['reasoning_tokens'])]
    n=sum(int(x['eligible']) for x in ctrl)
    t=next(r for r in csv.DictReader(open('trees.csv')) if r['k']==r['section']=='all')
    f=[r for r in csv.DictReader(open('funnel.csv')) if r['k']==r['section']=='all']
    assert int(t['n'])==n==14858
    assert sum(int(r['passed']) for r in f)==int(t['accepted'])
    assert int(t['full'])+sum(int(r['stopped']) for r in f)==n
    assert all(sum(int(r[a]) for a in ('other_parent','linear_only','prior_only','outside'))==int(r['stopped']) for r in f)
    for k in ('128','256','512'):
        rows=[r for r in csv.DictReader(open('correlation.csv')) if r['k']==k]
        assert all(float(r['rho'])>max(abs(float(r['lag_plus'])),abs(float(r['lag_minus']))) for r in rows)
    costs=[]
    for s in baseline:
        r=target(s)
        for ms in (0,.25,.4,.8,1.1):
            pp=(1.2*(r['step']-ms)/r['step']-1)*r['productive']/7*100
            costs.append(dict(k=s['k'],task=s['task'],saved_ms=ms,extra_pp=round(pp,5),accept_pct=round(r['accept']+pp,5)))
    save('costs.csv',costs)
    print('OK 6 full queries, TP2, 47229 tokens, 14864 measured windows, 14858 with 7-token lookahead. Phase tags verified. Scene route IDs identical to the separate H15 run on both ranks.')
if __name__=='__main__':main()
