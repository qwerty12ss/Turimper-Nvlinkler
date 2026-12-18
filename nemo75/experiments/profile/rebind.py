import importlib, engine
import ctypes as C
import batch.index as bi
importlib.reload(engine)
importlib.reload(bp)
def rebind(model,tag):
    sync()
    model.__class__=engine.Engine
    lib=STATE/("prof/"+tag+".so")
    model.lib=engine.native(lib)
    model.lib.init(model.emb,*model.head,model.final,model.norm,model.token,model.logits)
    base=0
    for i,typ in enumerate(engine.SHAPE):
        if typ=='E': continue
        args=model.refs[base:base+21]
        base+=21
        args+=[a for b in model.banks[i] for a in b.args()] if i in model.banks else [None]*8
        buf=engine.pointers(args)
        model.lib.push(int(i>=engine.SPLIT),buf,C.c_size_t(C.sizeof(buf)))
        if i in model.indices:
            args=model.indices[i].args()
            buf=engine.pointers(args)
            model.lib.set_index(base//21-1,buf,C.c_size_t(C.sizeof(buf)))
    model.reset()
    model.lib.capture(1)
    memory()
rebind(m,'dsa1')
bi.reserve(m,4096)
