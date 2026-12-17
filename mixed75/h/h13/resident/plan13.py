"""Optional CPU acceleration. Call install(resident13) once per process.
The Python planner remains the exact fallback for unsupported geometries.
"""
import ctypes as C
from pathlib import Path
import numpy as np
_lib=C.CDLL(str(Path(__file__).with_name('libplan13.so')))
_lib.plan13.argtypes=[C.c_void_p]*6
_lib.plan13.restype=C.c_int
_MAX_WORDS=3*6912+4*256+1

def install(module):
    ref=module._plan
    if getattr(ref,'_fast13',False):
        return
    def plan(meta,caps,hot,target):
        config=target.get('_plan13')
        if config is None:
            if len(caps)!=40 or sum(caps)!=6912 or len(target['cap'])!=40:
                return ref(meta,caps,hot,target)
            pre=np.zeros((40,256),dtype=np.int32)
            pre[0]=np.arange(256)
            for l in range(1,40):
                pre[l,:target['cap'][l]]=target['seed'][l]
            nc=np.array(caps,dtype=np.int32)
            nh=np.array([256]+target['cap'][1:],dtype=np.int32)
            config=target['_plan13']=(nc,pre,nh)
        m=np.ascontiguousarray(meta,dtype=np.int32)
        if m.shape!=(40,512):
            return ref(meta,caps,hot,target)
        words=np.empty(_MAX_WORDS,dtype=np.int32)
        info=np.empty(3+3*40,dtype=np.int32)
        n=_lib.plan13(*(a.ctypes.data for a in (m,*config,words,info)))
        if n==0:
            return None
        if n<0:
            raise RuntimeError(f'H13 CPU planner invalid geometry {n}')
        paths,at,count=info[:3].tolist()
        pairs=info[3:3+3*count].reshape(-1,3).tolist()
        return words[:n], [tuple(pair) for pair in pairs], paths, at
    plan._fast13=True
    module._plan=plan
