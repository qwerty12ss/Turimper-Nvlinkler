from bench import Variant,scores
MEM={1:'rebuild',2:'keepX',3:'dropW',4:'keepX_dropW',5:'keepX_prefetch128',6:'keepXS_dropW',
     7:'weave',9:'weave_stream',10:'weave_keepX'}
def variants(stage):
    if stage=='mem':m=MEM
    else:raise ValueError(stage)
    return [Variant()]+[Variant(f'{name}_{part}',mix13=i if part=='w13' else 0,mix2=i if part=='w2' else 0)
                   for i,name in m.items() for part in ('w13','w2')]
def combinations(rows,vs):
    choices=[]
    for op in ('w13','w2'):
        by=scores(rows,op,'screen')
        full=scores(rows,'full','screen')
        pool=[v for v in vs if v.name in by and not v.name.startswith('rebuild_')]
        choices.append(sorted(pool,key=lambda v:by[v.name]['median']+.5*full[v.name]['median']+.25*by[v.name]['floor'],reverse=True))
    for j,k in ((0,0),(0,1),(1,0)):
        a,b=choices[0][j],choices[1][k]
        yield Variant(f'{a.name}_{b.name}',mix13=a.mix13,mix2=b.mix2)
