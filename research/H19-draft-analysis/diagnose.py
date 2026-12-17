"""Fixed observations only. Do not fit or change the ranked tree."""
import csv,os,sys,json
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
T=Path(os.environ['T']); A=Path(os.environ['X18'])
sys.path.insert(0,str(T/'src'))
from trace import samples
def save(name,rows):
    with open('data/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def read(name):return list(csv.DictReader((A/'data'/(name+'.csv')).open()))
r=read('runs')
arms=['H15','H17','S','SP','D']
main={arm:[x for x in r if x['arm']==arm] for arm in arms}
ex={e['tag']:e for e in read('executed')}
groups=defaultdict(list)
for orders in zip(*main.values(),strict=True):
    assert len({q['prompt_hash'] for q in orders})==1 and len({q['id_hash'] for q in orders})==1
    x=orders[3]
    assert int(ex[x['tag']]['extra'])==1
    for cat in ['all',x['project'],x['action'],x['source'],'short' if int(x['generated'])<128 else 'other']:
        groups[cat].append(orders)
summary=[]
for cat,group in groups.items():
    def vals(row):return [int(float(q['windows'])) for q in row]
    def trunc(q):return int(float(q['windows'])+float(q['accepted'])+1-int(q['generated']))
    a=np.array([vals(row) for row in group])
    b=[row[3] for row in group];c=[trunc(x) for x in b]
    d=a[:,1]-a[:,3]
    stats=dict(category=cat,n=len(b),generated=sum(int(x['generated']) for x in b),sp_trimmed=sum(c),sp_partial=sum(q>0 for q in c),
        **{v:w for v,w in zip(arms,a.sum(0))},sp_vs_h17=d.sum(),sp_vs_s=(a[:,2]-a[:,3]).sum(),improve=(d>0).sum(),worse=(d<0).sum())
    summary.append(stats)
save('by_action',summary)
slices=defaultdict(Counter);pairs=defaultdict(Counter);traces=[];misses=defaultdict(Counter)
for d in samples(['train','test','hold','f128','f256','f512']):
    if d.name=='fox' and '-001-' in d.path.name:continue
    z=d.z;m=d.m;tr=m['tree'];t=m['target'];path=m['path'];c=m['count'].ravel()
    last=int(np.searchsorted(np.cumsum(c),len(z)-1));tail=int(c[:last+1].sum()-len(z)+1)
    idx=np.arange(len(c))[:,None];off=np.arange(8)[None,:]
    valid=off<c[:,None];active=valid&(path!=7);delivered=(d.beg[:,None]+off+1)<len(z)
    after=(d.beg[:,None]+off+1)>=len(z)
    assert np.array_equal(t[idx,path][valid&delivered],z[1:])
    traces.append(dict(split=d.group,name=d.name,tokens=len(z),executed=len(c),extra_windows=len(c)-last-1,
        extra_targets=c[last+1:].sum(),last_cut=tail,labels_seen=active.sum(),labels_past_end=(active&after).sum(),last_true_length=c[last]-tail,
        extra_update_terms=(active[last+1:]).sum(),partial_update_terms=(active[last]&after[last]).sum()))
    if d.name in ('fox','ledger'):continue
    for i in np.flatnonzero(d.mask):
        n=int(c[i]); stage='thought' if d.phase[i] else 'answer'
        tre=tr[i]; tok=m['ids'][i]; target=t[i]; scores=m['scores'][i]; cand=d.cand[i]
        # Compare verified labels attached to different nodes at equal depth.
        for u in range(1,8):
            level=tre[u,9]
            if level>=7:continue
            for v in range(u+1,8):
                if tre[v,9]!=level:continue
                if tre[u,8]==tre[v,8]:kind='siblings'
                elif tok[u]==tok[v]:kind='same_token_different_parent'
                else:continue
                assert tok[u]!=tok[v] or tre[u,8]!=tre[v,8]
                actual=bool(n>level and path[i,level] in (u,v))
                for label in ('all',d.group):
                    o=pairs[kind,label]
                    o['pairs']+=1;o['different']+=int(target[u]!=target[v]);o['one_on_path']+=int(actual)
                    o['one_on_path_different']+=int(actual and target[u]!=target[v])
                    o['both_in_top16_different']+=int(target[u]!=target[v] and target[u] in cand[level] and target[v] in cand[level])
        branch=False
        for j in range(min(n,7)):
            u=path[i,j]
            assert target[u]==d.gold[i,j]
            if j:
                k=tre[u,11];assert 0<=k<16
                external=cand[j-1,k]!=tok[u]
                if external:assert k==15
                branch|=tre[u,13]>0
                kind='injected' if external else ('first' if k==0 else 'other')
                col=0 if external else k
            else:kind='root';col=0
            ok=bool(d.inside[i,j]);stop=(j==n-1)
            y=target[u];best=cand[j,scores[j,col].argmax()];base=cand[j,scores[j,0].argmax()]
            for group in ('all',d.group,stage,d.name):
                for part in ('all',kind,'side' if branch else 'spine'):
                    b=slices[group,part]
                    b['seen']+=1;b['covered']+=int(ok);b['top1']+=int(best==y);b['row0']+=int(base==y)
                    b['unary']+=int(cand[j,0]==y);b['accepted']+=int(not stop)
                    b['stop']+=int(stop);b['stop_inside']+=int(stop and ok)
                    b['stop_outside16']+=int(stop and not ok and d.present[i,j])
                    b['stop_outside_head']+=int(stop and not d.present[i,j]);b['stop_top1']+=int(stop and best==y)
                    b['stop_leaf']+=int(stop and tre[u,12]==0)
                    b['stop_node7']+=int(stop and u==7)
                    b['stop_covered_leaf']+=int(stop and ok and tre[u,12]==0)
            if stop:
                leaf='node7' if u==7 else ('otherleaf' if tre[u,12]==0 else 'internal')
                bucket='top16' if ok else ('head' if d.present[i,j] else 'out')
                rec=misses[leaf,bucket]
                rec['n']+=1;rec['selector_correct']+=int(best==y)
                rec['slot_ge2']+=int(j>=1);rec['side']+=int(branch)
                rec['inj_parent']+=int(kind=='injected')
save('trace_end',traces)
save('paths',[dict(group=g,kind=k,**o) for (g,k),o in slices.items()])
save('pairs',[dict(kind=k,group=g,**o) for (k,g),o in pairs.items()])
save('first_miss',[dict(node=k,coverage=g,**o) for (k,g),o in misses.items()])
assert slices['all','all']['stop']==17321
