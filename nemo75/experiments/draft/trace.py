def trace_window(m,v,tag,n=4,count=12,ids=None):
    if ids is None:ids=samples[2][1]
    m.reset()
    m.clear_hist()
    for i in range(3):v.predict(ids[:n]);v.commit(n)
    with torchprofile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(count):
            v.predict(ids[n*i:n*i+n]);v.commit(n)
        sync()
    events=[]
    for evt in prof.events():
        if evt.device_type.name=='CUDA':
            events.append((evt.name,evt.device_index,evt.time_range.start,evt.time_range.end))
    (STATE/'prof'/(tag+'.json')).write_text(json.dumps(events))
    table={}
    for d in [0,1]:
        t=Counter()
        for name,device,a,b in events:
            if d!=device: continue
            key=name.split('(')[0].split('<')[0].removeprefix('void ')
            t[key]+=(b-a)/count/1000
        print(tag,d,[(k,round(v,3)) for k,v in t.most_common(10)])
        table[d]=dict(t)
    (here/'experiments/draft'/(tag+'.json')).write_text(json.dumps(table,indent=2))
