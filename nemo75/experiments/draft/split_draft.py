"""Hold the target prefix fixed and alternate draft schedules and lookups."""
def split_trials(session,text,limit,ref,tag,repeats=3,variants=(0,1,7,25,31,32,63,127)):
    assert session.prefix and session.prefix.request==(text,"low")
    p=session.spec.draft
    original=p.lib
    lib=C.CDLL(str(STATE/'prof/split_draft.so'))
    for op in ('draft_init','propose','extend_draft','split_config'):getattr(lib,op).restype=C.c_char_p
    ws=[p.args[i].chunk(2)[1].contiguous().to(1) for i in [5,9,10,11,12]]
    addresses=engine.pointers(ws)
    rows=[]
    p.lib=lib
    try:
        for rep in range(repeats):
            for flag in variants[::1 if rep%2==0 else -1]:
                err=lib.split_config(addresses,flag)
                if err:raise RuntimeError(err.decode())
                p.configure(4)
                mini=session.ask(text,min(32,limit),reuse=True)
                row=session.ask(text,limit,reuse=True)
                assert row['cached']==row['input_tokens']
                assert row['sha256']==ref['sha256']
                if not flag&32:
                    assert (row['windows'],row['proposals'])==(ref['windows'],ref['proposals'])
                row.pop('text')
                row.update(flags=flag,trial=rep,miss=cache.check(False)[0])
                print("split",rep,flag,row['decode_tps'],row['windows'],row['proposals'],row['miss'],flush=True)
                rows.append(row)
                (here/'experiments/draft'/(tag+'.json')).write_text(json.dumps(rows,indent=2))
    finally:
        sync()
        p.lib=original
        p.configure(4)
    return rows
