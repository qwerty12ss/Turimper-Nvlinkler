from bench import *
import sys

def v_sum():
    return [Variant()]+[Variant(f'{["map","logical","mask"][mode]}_{w}x{b}',sumchoice=mode*10000+w*1000+b)
                for mode in range(3) for w,b in [(1,128),(2,64),(2,128),(4,32),(4,64)]]
def select(vs,rows,kind):
    avg=summary(rows)
    by=scores(avg,'full','screen')
    score=lambda v:by[v.name]['median']+.15*by[v.name]['floor']
    top=sorted(vs[1:],key=score,reverse=True)
    chosen=top[:2]
    if kind=='sum':
        tails=scores(avg,'tail','screen')
        for mode in range(3):
            gp=[v for v in top if v.sumchoice//10000==mode]
            best=max(gp,key=lambda v:tails[v.name]['median'])
            if best not in chosen:chosen.append(best)
    else:
        for mode in ('w13','w2'):
            one=scores(avg,mode,'screen')
            best=max((v for v in top if v.name in one),key=lambda v:one[v.name]['median'])
            if best not in chosen:chosen.append(best)
    return [vs[0]]+chosen
def main():
    kind,out=sys.argv[1:3]
    out=Path(out)
    streams=init(kind)
    if kind=='sum':
        vs=v_sum()
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):edges(s,vs)
    else:
        import families
        vs=families.variants(kind)
    results=[];rows=[]
    work=[Pair(src,streams,vs,results) for src in ORDER]
    csvfile(out/'checks.csv',results)
    for pair in work:
        k=pair.k
        if kind=='sum':
            rows.extend(pair.test(vs,'tail',13,32,12,1000,'screen'))
            rows.extend(pair.test(vs,'sum',13,32,12,1100,'screen'))
        else:
            for part in ('w13','w2'):
                pool=[v for v in vs if (v.mix13 and not v.mix2 if part=='w13' else v.mix2 and not v.mix13)]
                if pool:rows.extend(pair.test([vs[0]]+pool,part,9,8,6,1302,'screen'))
        rows.extend(pair.test(vs,'full',9,8,6,1200,'screen'))
        csvfile(out/'raw.csv',rows)
        print('screen',k,len(vs)-1,'ok',flush=True)
    shortlist=select(vs,rows,kind)
    if kind!='sum':
        import families
        for v in families.combinations(summary(rows),vs):
            if v in shortlist:continue
            if v not in vs:
                for pair in work:
                    for r,s in enumerate(streams):
                        with torch.cuda.device(r),torch.cuda.stream(s):
                            x=pair.data[r];a=pair.out[r,'H11K'];b=pair.out[r,v.name]=alloc()
                            run(x,b,s.cuda_stream,v,'full',True)
                            temp=alloc()
                            run(x,temp,s.cuda_stream,Variant(),'full',True)
                            s.synchronize()
                            n=verify(temp,b)
                            results.append(dict(k=pair.k,gpu=r+3,variant=v.name,unique=n,bitdiff=0))
                vs.append(v)
            shortlist.append(v)
        csvfile(out/'checks.csv',results)
    print('verify',','.join(v.name for v in shortlist),flush=True)
    for pair in reversed(work):
        rows.extend(pair.test(shortlist,'full',15,8,6,1475,'verify'))
        csvfile(out/'raw.csv',rows)
        print('ABBA and BAAB',pair.k,flush=True)
    avg=summary(rows);csvfile(out/'summary.csv',avg)
    s=scores(avg,'full','verify')
    selected=[name for name,a in s.items() if a['median']>=.15 and a['floor']>0 and a['minwins']>=8 and a['wins']>=60]
    winner=max(selected,key=lambda name:s[name]['median'],default='H11K')
    summaryfile=dict(selected=winner,scores=s,variants={v.name:vars(v) for v in vs})
    (out/'choice.json').write_text(json.dumps(summaryfile,indent=2)+'\n')
    print('Finalists',json.dumps(s),flush=True)
    print(kind,'selected',winner,flush=True)
if __name__=='__main__':main()
