"""Resolve slot 6 winner or fall back to its verified reference."""
import active_install as A,control6
import json
from gen_bank2 import settings
def prior():
    out=control6.prior()
    d=A.HERE/'active13-results'
    if (d/'pass.sha256').is_file():
        c=json.loads((d/'choice.json').read_text())
        assert c['control']==out
        if c['selected']!='unchanged':
            cfg=A.accepted13()
            assert cfg['grouped']==out['grouped']
            out=dict(merged=cfg['merged'],grouped=cfg['grouped'],stage='active13')
    settings(out['grouped'])
    return out
if __name__=='__main__':print(prior()['grouped'])
