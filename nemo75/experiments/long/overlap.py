run('experiments/profile/swap.py')
swap(m,session,'staging2')
def overlap_test(rp,name):
    rows=[]
    for trial,order in enumerate([(0,11,10,13,12),(12,13,10,11,0)]):
        for mode in order:
            m.lib.schedule(mode)
            m.lib.capture(1)
            rp.once(place=False)
            for cold in (True,False):
                row=rp.once(min(16,8192/len(rp.tokens)),place=cold)
                row.update(trial=trial,mode=mode)
                rows.append(row)
                (here/'experiments/long'/(name+'.json')).write_text(json.dumps(rows,indent=2))
                cache.check(True)
    return rows
long_rows=overlap_test(rp,'load262')
del rp
small=Replay(session,here,4096,limit=512)
short_rows=overlap_test(small,'load4096')
