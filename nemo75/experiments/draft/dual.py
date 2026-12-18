def dual(m,include=(6,7,11,12)):
    m.remote={}
    for ordinal in range(len(m.refs)//21):
        args=[]
        for k in (6,7,11,12):
            t=m.refs[21*ordinal+k]
            if t is None or k not in include:
                args.append(None)
            else:
                args.append(t.chunk(2)[1].to(1-t.device.index))
        m.remote[ordinal]=args
        m.lib.set_peer(ordinal,engine.pointers(args))
    sync()
    memory()
