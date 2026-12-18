"""Paired vocabulary selection on actual answers. Reset temporal hints on every request."""
from contextlib import contextmanager
import ctypes as C
import numpy as np

def calibration_map():
    train=np.load(STATE/'prof/probe_train.npy')
    return (np.bincount(train[:,4].astype(int),minlength=262144)>0).astype(np.uint8)

@contextmanager
def guided(session,configuration):
    width,common,pick_mode,prior,recent=configuration
    sp=session.spec
    p=sp.draft
    original=p.lib
    before=p.mode
    lib=C.CDLL(str(STATE/'prof/hint.so'))
    for op in ('draft_init','propose','extend_draft','hints_init','begin_history'):
        getattr(lib,op).restype=C.c_char_p
    lib.subset.argtypes=[C.c_int,C.c_float,C.c_float]
    lib.hints_init.argtypes=[C.c_int,C.c_float,C.c_float,C.c_void_p]
    counts=calibration_map()
    old=sp.decode
    def fresh(*args,**kw):
        if pick_mode==2:
            error=lib.begin_history()
            if error:raise RuntimeError(error)
        return old(*args,**kw)
    try:
        p.lib=lib
        assert not lib.subset(common,0.,0.)
        err=lib.hints_init(pick_mode,prior,recent,counts.ctypes.data)
        if err:raise RuntimeError(err)
        p.configure(width)
        sp.decode=fresh
        yield
    finally:
        sp.decode=old
        p.lib=original
        p.configure(before)

HISTORY=[
    (2,8192,0,0,0),
    (2,8192,1,0,0),
    (2,8192,2,0,6),
    (2,8192,2,4,6),
    (1,8192,2,4,6),
    (1,4096,2,4,6),
    (2,4096,2,4,6),
    (2,8192,2,10,12),
]

def paired_history(session,save,modes=range(8),indices=range(8),repeat=2,limit=384):
    data=[]
    for i in indices:
        text=fixed_input(session,here,i,3840)
        session.prefix=None
        session.ask(text,32,reuse=True)
        session.decode=Session.decode.__get__(session)
        try:ref=session.ask(text,limit,reuse=True)
        finally:del session.decode
        for rep in range(repeat):
            for mode in modes[::1 if (i+rep)%2==0 else -1]:
                with guided(session,HISTORY[mode]):
                    session.ask(text,24,reuse=True)
                    r=session.ask(text,limit,reuse=True)
                    assert r['sha256']==ref['sha256']
                    r.pop('text')
                    r.update(id=i,trial=rep,setting=mode,configuration=HISTORY[mode],miss=cache.check(False)[0])
                    data.append(r)
                    print('hints',i,rep,mode,r['windows'],r['accepted'],r['decode_tps'],r['miss'],flush=True)
                    (here/'experiments/draft'/(save+'.json')).write_text(json.dumps(data,indent=2))
    cache.check(True)
    return data
