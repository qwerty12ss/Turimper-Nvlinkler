load('validate')
def transport(mask):
    sync()
    m.lib.set_transport.restype=C.c_char_p
    error=m.lib.set_transport(mask)
    if error:raise RuntimeError(error)
def wire_ab(text,tag,limit=384,masks=(0,1,2,4,8,7,15),widths=(2,5)):
    data=[]
    ctrl=observe(text,0,limit)
    for j,k in enumerate(tuple(masks)+tuple(masks)[::-1]):
        transport(k)
        for depth in widths[::1 if j%2==0 else -1]:
            r=observe(text,depth,limit)
            assert r['sha256']==ctrl['sha256']
            data.append(dict(mask=k,**r))
            (lab/(tag+'.json')).write_text(json.dumps(dict(greedy=ctrl,rows=data),indent=2))
    transport(0)
    print(tag,'done',time.strftime('%T'),flush=True)
def cold_short(text,tag,sizes=(328,336,340,344),limit=256):
    data=[]
    origin=s.auto_slots
    try:
        for i,k in enumerate(tuple(sizes)+tuple(sizes)[::-1]):
            s.auto_slots=(k,320,max(k,344))
            for rep in range(2):
                torch.cuda.empty_cache()
                for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
                try:
                    r=observe(text,2,limit,fresh=True)
                except torch.cuda.OutOfMemoryError:
                    print('not enough memory',k)
                    s.prefix=None
                    sync()
                    torch.cuda.empty_cache()
                    break
                if data:assert r['sha256']==data[0]['sha256']
                peak=[round(torch.cuda.max_memory_reserved(d)/2**20) for d in (0,1)]
                slack=[int(torch.cuda.mem_get_info(d)[0]/2**20) for d in (0,1)]
                data.append(dict(requested=k,slots=m.resident_average,rep=rep,free=slack,peak=peak,**r))
                print('slots',m.resident_average,peak,slack)
                (lab/(tag+'.json')).write_text(json.dumps(data,indent=2))
    finally:s.auto_slots=origin
