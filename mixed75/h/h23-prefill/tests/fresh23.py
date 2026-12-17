"""Fresh module import must activate all wrappers, even if module and flag names once coincided."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pp20
assert pp20.early20 is True and pp20._short20_enabled is True and pp20._policy20_enabled is True
assert pp20.begin.__module__=='policy20'
for module in (pp20.short20,pp20.policy20):
    old=pp20.begin
    module.enable(pp20)
    assert old is pp20.begin
print('fresh import and idempotence PASS')
