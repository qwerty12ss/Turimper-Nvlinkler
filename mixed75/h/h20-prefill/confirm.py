"""Run by the single-tenant private runner after shadow diagnostics and isolated trials."""
from diagnose import paired,release
def cleanpair(k,m,rep,invert=False):
    for v in ([m,0] if invert else [0,m]):
        obs(f'clean{rep}k{k}m{v}',k,v,'clean',3)
def exam(k,m,prefix='test',ref=None,repeat=False):
    assert m and k in [128,256,512]
    a=ref or f'{prefix}k{k}m0'
    b=f'{prefix}k{k}m{m}'
    if ref is None:obs(a,k,0,'audit',2,watch=1)
    obs(b,k,m,'audit',2,watch=2)
    paired(a,b)
    if repeat:
        c=f'{prefix}againk{k}m{m}'
        obs(c,k,m,'audit',2,watch=2)
        paired(a,c)
    return a,b
def cycle(k,m,invert=False):
    cleanpair(k,m,1,invert)
    exam(k,m,repeat=True)
    release(k)
    cleanpair(k,m,2,not invert)
def monitor(k,m):
    ctr=obs(f'bits{k}p0',k,0,'audit',2)
    new=obs(f'bits{k}p{m}',k,m,'audit',2)
    for x,y in zip(ctr,new):compare(x,y)
