def set_remote(m):
    for ordinal,args in m.remote.items():
        m.lib.set_peer(ordinal,engine.pointers(args))

def sweep(m,v,n=4,count=24):
    results=[]
    for mode in [0,1,2,3,4,5]:
        m.lib.schedule(mode)
        m.reset()
        ids=samples[2][1]
        proposed=v.predict(ids[:n])
        if mode==0:ref=v.logits[:n].clone()
        else:torch.testing.assert_close(v.logits[:n],ref,rtol=0,atol=0)
        v.commit(n)
        row=[]
        for seq in [ids,samples[1][1],ids]:
            m.reset()
            m.clear_hist()
            start=time.perf_counter()
            for j in range(count):
                v.predict(seq[j*n:j*n+n])
                v.commit(n)
            ms=1000*(time.perf_counter()-start)/count
            row.append([round(ms,3),round(m.hit_rate(),4)])
        print(mode,row)
        results.append(row)
    (here/'experiments/draft'/('sweep'+str(n)+'.json')).write_text(json.dumps(results,indent=2))
