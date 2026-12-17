import sys,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import policy20
routes=sys.modules['k7_routes']=types.SimpleNamespace()
calls=[]
engine=types.SimpleNamespace(begin=lambda cfg,rank:calls.append((cfg,rank)))
policy20.enable(engine)
for n in (0,1,1280,1792,2048,2304,4607,4608,131072,262144,524288):
    for mode in (18171,24001,24002,24003,24005,24006,24007,24009,24013):
        routes.remaining=n
        cfg=dict(pp20=mode)
        engine.begin(cfg,1)
        res,rank=calls[-1]
        assert rank==1 and cfg==dict(pp20=mode)
        assert res['pp20']==(1787 if n>=4608 else 9979 if n in (1792,2048) else 0)
        assert res.get('moe24')==(mode-24000 if n>=4608 and mode!=18171 else None)
assert len(calls)==99
print('99 dispatches exact')
