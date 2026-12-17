"""Use the V2 gradient on the original packed V1 trace. Keep a separate CPU-only class."""
import sys,os,inspect,textwrap
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path[:0]=['v2','v2/src']
from closed import extend
from offline_edge import *
import h22_fit
s=inspect.getsource(Learner)
s=s.replace('        i,j,idx,ids,gold,prev,hit,mask=fields(d)','''        d,extra=extend(d)
        i,j,idx,ids,gold,prev,hit,mask=fields(d)
        wt=torch.from_numpy(np.where(extra,self.additional,1.).astype('f'))''')
s=s.replace("mix_rows(q,c).T@hk/len(kk)","mix_rows(q*wt[kk,None],c).T@hk/wt[kk].sum()")
s=s.replace("backnorm(s,f.norm,gh)/n","backnorm(s,f.norm,gh*wt[:,None])/wt.sum()")
assert 'q*wt' in s and 'gh*wt' in s
ns=dict(vars(h22_fit),extend=extend)
exec(s,ns)
import offline_edge as off
off.Learner=ns['Learner']
def verify(f):
    orig=extra=same=right=0
    for r,a in samples():
        for j in range(0,len(a),PACK):
            q=a[j:j+PACK]
            d,m=extend(q)
            i,k,p,ids,gold,parent,hit,avail=fields(d)
            mask=~m
            truth=d['teacher'][i,p]
            oi,ok,op,_,og,*_=fields(q)
            assert np.array_equal(q['teacher'][oi,op],truth[mask])
            assert np.array_equal(og,gold[mask])
            orig+=len(og);extra+=int(m.sum())
            if not m.any():continue
            u=np.column_stack([ids[m],gold[m]])
            w=f.rows(t.from_numpy(u))
            top=dot_rows(w,as_cpu(truth[m])).argmax(-1).numpy()
            right+=int((u[np.arange(len(top)),top]==gold[m]).sum())
    print('original extra top',orig,extra,right,flush=True)
    assert orig==13481 and extra>0 and right>.99*extra
if __name__=='__main__':
    f=Frozen();verify(f)
    rows=[]
    for args in [(1,'soft',1.),(6,'edge',.5),(7,'edge',.5),(7,'gap',.5),(7,'edge',1.)]:
        for extra in [0,.25,1.]:
            off.Learner.additional=extra
            row=run(f,*args);row['additional']=extra
            rows.append(row)
            with open('data/closed.csv','w') as fout:
                w=csv.DictWriter(fout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
