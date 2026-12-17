from targets import *
import json,sys
ROOT=Path(Path('root').read_text().strip())
def read(s):
    k,t=s['k'],s['task']
    out=ROOT/f'T16-{k}-{t}'
    if not (out/'valid').is_file():return
    f=np.load(out/'r0.npz')
    other=np.load(out/'r1.npz')
    z=np.array(json.loads((out/'ids.json').read_text()))
    m={k:f[k] for k in f.files}
    for key in m:assert np.array_equal(m[key],other[key])
    n=m['count'][:,0];ii=np.arange(len(n))
    ids=m['ids'];tree=m['tree'];path=m['path'];targets=m['target']
    ok=np.arange(8)<n[:,None]
    assert len(n)==int(float(s['windows']))+1
    assert (n[:-1]-1).sum()==int(float(s['accepted']))
    assert np.array_equal(ids[ii[:,None],path][ok][:len(z)],z)
    assert np.array_equal(targets[ii[:,None],path][ok][:len(z)-1],z[1:])
    assert (tree[:,1:,8]<np.arange(1,8)).all() and (tree[:,1:,8]>=0).all()
    assert np.array_equal(tree[:,1:,10],ids[:,1:])
    assert (tree[ii[:,None],tree[:,1:,8],9]+1==tree[:,1:,9]).all()
    a=n.cumsum()-n
    m['begin']=a;m['n']=n;m['gold']=z;m['reason']=a<int(s['reasoning_tokens'])
    return m
def play(s,m):
    r=[]
    k,t=s['k'],s['task']
    z=m['gold'].tolist();seen=[]
    for i,(pos,c,tree,ids,top,tgt,path) in enumerate(zip(m['begin'],m['n'],m['tree'].tolist(),m['ids'].tolist(),m['rawtop'].tolist(),m['target'].tolist(),m['path'].tolist())):
        if pos+7>=len(z):break
        row=dict(k=k,task=t,section='reasoning' if m['reason'][i] else 'answer')
        gold=z[pos+1:pos+8]
        cand=[set() for _ in range(7)]
        prefix=[()]
        for j in range(1,8):
            p,dep=tree[j][8:10]
            prefix.append(prefix[p]+(ids[j],))
            assert len(prefix[-1])==dep
            cand[dep-1].add(ids[j])
        def oracle(rules):
            return next((d for d,g in enumerate(gold) if g not in rules[d]),7)
        def reached(nodes):
            return max(len(u) for u in nodes if tuple(gold[:len(u)])==u)
        assert reached(prefix)==c-1
        row['kept']=int(c-1)
        row['linear']=oracle([{v} for v in top])
        row['reparent']=oracle(cand)
        aug=[r|{v} for r,v in zip(cand,top)]
        row['with_linear']=oracle(aug)
        row['with_history']=oracle([r|set(sum(seen,[])) for r in aug])
        row['any_depth']=oracle([set(ids[1:]+top)]*7)
        if c<8:
            parent=path[c-1];d=c-1
            row['stop']='children_missed' if any(u[8]==parent for u in tree[1:]) else ('other_branch_deeper' if cand[d] else 'tree_ended')
            row['missing']='other_parent' if gold[d] in cand[d] else ('linear_only' if gold[d]==top[d] else ('prior_only' if any(gold[d] in u for u in seen) else 'outside'))
        else:row['stop']=row['missing']='full'
        seen=(seen+[tgt])[-2:]
        def expand(reverse=False):
            nodes=list(prefix)
            if reverse:
                order=list(range(7,-1,-1))
            else:order=list(range(8))
            for j in order:
                v=nodes[j];d=len(v)
                if d>=7:continue
                q=v+(top[d],)
                if q not in nodes:
                    order.append(len(nodes))
                    nodes.append(q)
                    if len(nodes)==16:break
            for extra in [1,2,4,8]:
                name=('rev' if reverse else 'ext')+str(extra)
                row[name]=reached(nodes[:8+extra])
                row[name+'cost']=min(len(nodes)-8,extra)
        expand();expand(True)
        r.append(row)
    return r
def aggregate(rows):
    for k,t in sorted({(x['k'],x['task']) for x in rows})+[('all','all')]:
        for phase in ('all','reasoning','answer'):
            subset=[r for r in rows if (k=='all' or (r['k'],r['task'])==(k,t)) and (phase=='all' or r['section']==phase)]
            n=len(subset);base=sum(x['kept'] for x in subset)
            out=dict(k=k,task=t,section=phase,n=n,accepted=base,per_window=round(1+base/n,5))
            for field in ('stop','missing'):
                hist=Counter(r[field] for r in subset)
                for key in ('full','children_missed','other_branch_deeper','tree_ended') if field=='stop' else ('other_parent','linear_only','prior_only','outside'):
                    out[key]=hist[key]
            for u in list(rows[0])[4:]:
                if u in ('stop','missing'):continue
                y=sum(x[u] for x in subset)
                if u.endswith('cost'):out[u]=round(y/n,5)
                else:
                    out[u+'_delta']=y-base
                    out[u+'_gain_pct']=round(100*(y-base)/(base+n),5)
                    out[u+'_pp_K7']=round(100*(y-base)/(7*n),5)
            yield out
if __name__=='__main__':
    rows=[]
    for s in baseline:
        m=read(s)
        if m is None:continue
        rows.extend(play(s,m))
    tab=list(aggregate(rows))
    save('trees.csv',tab)
    for r in tab:
        if r['section']!='all' and r['k']!='all':continue
        print(*(r[k] for k in ('k','task','section','n','full','other_parent','linear_only','prior_only','outside')),*[round(r[f+'_gain_pct'],2) for f in ('linear','reparent','with_linear','with_history','any_depth','ext1','ext2','ext4','ext8','rev1','rev4')])
