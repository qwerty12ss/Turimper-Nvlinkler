"""Read the actual projection/LRU choices in an H12 stopped copy, never write it."""
from stage4_install import *
R5=PERF/'tp2-H12-round5-engine-1216'
def config(d=R5):
    assert d.resolve()==d and (d/'STOP').is_file()
    assert before(d,SLOT,['h12_combine.so'])==selected('combine')
    assert before(d,BACK,[TOP,OPT,RUN])['joint']==838
    settings=dict(merged=100,grouped=41610,keep=0)
    names={'h12_combine.so':'combine.so','h12_merge.so':'merge.so',OPT:'opt.so','h12_sum.so':'sum.so'}
    for stage in ('pairmix','stride13','keep8'):
        if (d/backup(stage)).exists():
            active=before(d,backup(stage),ALLOW4[stage])
            assert active==validated(stage)
            if stage=='keep8':
                settings['keep']=active['mode']
                names[KSO]='keep8.so'
            else:
                assert settings['grouped']==41610 and settings['merged']==100
                settings.update(merged=active['merged'],grouped=active['grouped'])
                names['h12_'+stage+'.so']=stage+'.so'
    if (settings['merged'],settings['grouped'])==(100,41610):before(d,SLOT,[FUSED,'mixwrap.py'])
    if settings['keep']==0:
        before(d,BACK,[RHELP,'mixed.py'])
        assert (d/CACHE).read_bytes()==(REF/CACHE).read_bytes()
    for path,source in names.items():assert (d/path).read_bytes()==(HERE/source).read_bytes(),path
    for name in ('profiles/512.json','mix.json'):
        assert (d/name).read_bytes()==(REF/name).read_bytes()
    assert digest((Path((d/'runtime').read_text().strip())/'libstage.so').read_bytes())==RUNTIME_SHA
    return settings
if __name__=='__main__':print(config())
