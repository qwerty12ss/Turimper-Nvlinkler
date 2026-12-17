def reuse(k,m,b=0):
    for j in range(4):
        for v in ([m,b] if j%2==0 else [b,m]):
            obs(f'reuse{j}k{k}m{v}',k,v,'clean',2,keep=1)
