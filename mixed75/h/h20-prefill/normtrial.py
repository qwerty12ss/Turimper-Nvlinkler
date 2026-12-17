"""Small incremental trial in a separate request after the final primary measurements."""
from pathlib import Path
import shutil
for src in ('n20.py','hcn20.py'):
    shutil.copyfile(F/'src'/src,W/src)
def ntrial():
    assert (F/'data'/'finalk512m0-vs-finalagaink512m1787.csv').exists()
    obs('checkN128',128,3835,'clean',1,shadow=1)
    for i,m in enumerate([1787,3835,3835,1787]):
        obs(f'joinN{i}k128m{m}',128,m,'clean',1)
safe_run(ntrial)
