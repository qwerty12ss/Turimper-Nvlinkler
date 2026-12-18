def compare_flags(text,tag,limit=768):
    record=[]
    sequence=[0,3,1,2]
    control=observe(text,0,limit)
    for f in sequence+sequence[::-1]:
        flags(f)
        for depth in ([2,5] if len(record)%4==0 else [5,2]):
            r=observe(text,depth,limit)
            assert control['sha256']==r['sha256']
            record.append(dict(mask=f,**r))
            (lab/(tag+'.json')).write_text(json.dumps(dict(greedy=control,rows=record),indent=2))
    flags(3)
def compare_slots(text,tag,limit=768):
    data=[]
    control=observe(text,0,limit)
    for capacity in (296,272,288,296):
        s.extended_slots=capacity
        for d in (5,2,5):
            r=observe(text,d,limit)
            assert r['sha256']==control['sha256']
            data.append(dict(slots=m.resident_average,free=free(),**r))
            (lab/(tag+'.json')).write_text(json.dumps(dict(greedy=control,rows=data),indent=2))
def extension(text,tag):
    calls=[]
    for suffix in ('',' x',' x y',' x z z',' x y z '*20,' x y z '*50):
        t=text+suffix
        r=observe(t,5,96)
        z=observe(t,0,96)
        assert r['sha256']==z['sha256']
        calls.append(dict(suffix=len(suffix),free=free(),control=z,measured=r))
        (lab/(tag+'.json')).write_text(json.dumps(calls,indent=2))
