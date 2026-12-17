"""Verify the exact dispatch boundary and forwarding without CUDA."""
from types import SimpleNamespace
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import warm20
k=SimpleNamespace(remaining=0)
sys.modules['k7_routes']=k
e=SimpleNamespace(begin=lambda c,r:(c['pp20'],c['watch20'],r))
warm20.enable(e)
original=e.begin
warm20.enable(e)
assert original is e.begin
for a in [0,1,1280,1792,2048,2304,4607,4608,4609,524288]:
    k.remaining=a
    for rank in [0,1]:
        for m in [0,1787,3835,5883]:
            cfg={'pp20':m,'watch20':2}
            selected=(m if m!=5883 else 1787 if a>=4608 else 0)
            assert e.begin(cfg,rank)==(selected,2,rank)
            assert cfg['pp20']==m
print('PASS dispatch M2 at 4608 and unchanged alternative paths')
import policy20
policy20.enable(e)
original=e.begin
policy20.enable(e)
assert original is e.begin
for a in [0,1,1280,1792,2048,2304,4607,4608,4609,524288]:
    k.remaining=a
    for rank in [0,1]:
        cfg={'pp20':18171,'watch20':2}
        path=1787 if a>=4608 else 9979 if a in (1792,2048) else 0
        assert e.begin(cfg,rank)==(path,2,rank) and cfg['pp20']==18171
print('PASS policy 18171, cold, partial and two short GDN cases')
