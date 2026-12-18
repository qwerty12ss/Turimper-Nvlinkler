# Rebind the one-process native runtime after discarding low-frequency experts.
# No change to weights or route table beyond shrinking the resident subset.
import ctypes as C
import shutil
import engine
def trim(model,slots):
    assert slots<=min(b.capacity for pair in model.banks.values() for b in pair)
    sync()
    for banks in model.banks.values():
        for bank in banks:
            if bank.capacity!=slots:
                bank.hot=bank.hot[:slots].clone()
                bank.capacity=slots
                torch.cuda.empty_cache()
                bank.slot.masked_fill_(bank.slot>=slots,-1)
    sync()
    torch.cuda.empty_cache()
    lib=STATE/('prof/baseline'+str(slots)+'.so')
    if not lib.exists():shutil.copyfile(STATE/'libnemo75.so',lib)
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
    model.reset()
    model.lib.capture(1)
    memory()
trim(m,309)
