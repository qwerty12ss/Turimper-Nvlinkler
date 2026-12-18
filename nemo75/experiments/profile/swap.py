"""Rebind a fresh DSO to immutable TP2 pointers for a lab-only CUDA A/B."""
def swap(m,session,tag):
    sync()
    if session.spec:m.lib.release_verify()
    torch.cuda.empty_cache()
    importlib.reload(engine)
    m.__class__=engine.Engine
    m.lib=lib=engine.native(STATE/f"prof/{tag}.so")
    lib.init(m.emb,*m.head,m.final,m.norm,m.token,m.logits)
    base=0
    for i,typ in enumerate(engine.SHAPE):
        if typ=='E': continue
        args=m.refs[base:base+21]
        b=m.banks.get(i)
        args+=[a for bank in b for a in bank.args()] if b else [None]*8
        ptr=engine.pointers(args)
        lib.push(int(i>=engine.SPLIT),ptr,C.c_size_t(C.sizeof(ptr)))
        lib.set_peer(base//21,engine.pointers(m.remote[base//21]))
        if i in m.indices:
            ptr=engine.pointers(m.indices[i].args())
            lib.set_index(base//21,ptr,C.c_size_t(C.sizeof(ptr)))
        if b:
            r=m.residency
            for d in (0,1):
                lib.set_policy(base//21,d,r.scores[i][d],r.stats[d],128,*r.work[d])
        base+=21
    m.reset()
    lib.set_striped(int(any(getattr(t,"stripe",0) for t in m.refs)))
    lib.capture(1)
    if session.spec:
        v=session.spec.verifier
        lib.setup_verify(v.width,v.tokens,v.logits,v.hidden)
    session.prefix=None
    m.residency.before_prefill()
    memory()
