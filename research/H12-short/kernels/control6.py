"""Resolve only positively selected signed upstream candidates."""
import stripe_install as S
import json
from gen_active13 import settings
def prior():
    roots=S.W.config()
    assert roots==dict(merged=110001,grouped=111182,keep=4),roots
    stage='pairmix'
    prev=roots
    for name,get in [('words',S.accepted),('stripes',S.winner)]:
        d=S.HERE/(name+'-results')
        if not (d/'pass.sha256').is_file():continue
        choice=json.loads((d/'choice.json').read_text())
        assert choice['r5']==roots
        if choice['selected']=='unchanged':continue
        prev=get()
        assert prev['control']==roots
        stage=name
    settings(prev['merged'])
    assert prev['grouped']==111182 or prev['grouped'] in {k+20000 for k,*_ in S.variants(2)}
    return dict(merged=prev['merged'],grouped=prev['grouped'],stage=stage)
if __name__=='__main__':print(prior()['merged'])
