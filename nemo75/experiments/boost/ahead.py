def ahead_sweep(text,tag,limit=1):
    origin=s.prefetch_fraction
    fractions=[.2,.35,.5,.75,1.,.1,0.04]
    data=[]
    try:
        for i,k in enumerate(fractions+fractions[::-1]):
            s.prefetch_fraction=k
            r=observe(text,0,limit,fresh=True)
            if data:assert r['sha256']==data[0]['sha256']
            data.append(dict(fraction=k,**r))
            (lab/(tag+'.json')).write_text(json.dumps(data,indent=2))
    finally:s.prefetch_fraction=origin
