from tree import *
import hashlib
def main():
    ctrl=[];rows=[]
    for s in baseline:
        m=read(s)
        if m is None:continue
        k,t=s['k'],s['task']
        out=ROOT/f'T16-{k}-{t}'
        fn=t+'.txt'
        ref=Path(os.environ['L'])/'results'/f'H15-{k}-{t}-warm'
        assert (ref/fn).read_bytes()==(out/fn).read_bytes()
        same_hashes=(ref/(t+'.hashes')).read_bytes()==(out/(t+'.hashes')).read_bytes()
        cnt=m['n'];n=int(float(s['windows']))
        assert np.array_equal(cnt,np.fromfile(raw/f'H15-{k}-{t}-audit/0.lengths',np.uint8))
        cfg=json.loads((out/(t+'.json')).read_text())
        assert all(cfg[x]==json.loads((ref/(t+'.json')).read_text())[x] for x in ('request_sha256','image_sha256','input_sha256'))
        ctrl.append(dict(k=k,task=t,tokens=len(m['gold']),same_ids=True,same_text=True,same_request=True,same_image=True,same_input=True,same_output_hashes=same_hashes,same_accept_lengths=True,same_tp_data=True,verified=len(cnt),windows=n,eligible=int((m['begin']+7<len(m['gold'])).sum())))
        q=play(s,m)
        for group in ('all','reasoning','answer'):
            b=[r for r in q if group=='all' or r['section']==group]
            for d in range(7):
                enters=[r for r in b if r['kept']>=d]
                miss=[r for r in enters if r['kept']==d]
                hist=Counter(r['missing'] for r in miss)
                rows.append(dict(k=k,task=t,section=group,depth=d+1,entered=len(enters),stopped=len(miss),passed=len(enters)-len(miss),other_parent=hist['other_parent'],linear_only=hist['linear_only'],prior_only=hist['prior_only'],outside=hist['outside']))
    save('control.csv',ctrl)
    for section in ('all','reasoning','answer'):
        for d in range(1,8):
            b=[r for r in rows if r['depth']==d and r['section']==section and r['k']!='all']
            row=dict(k='all',task='all',section=section,depth=d,**{u:sum(r[u] for r in b) for u in list(b[0])[4:]})
            rows.append(row)
            if section=='all':print(*list(row.values())[3:])
    save('funnel.csv',rows)
if __name__=='__main__':main()
