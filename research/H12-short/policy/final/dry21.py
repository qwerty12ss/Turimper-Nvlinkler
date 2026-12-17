"""Verify the installer preflight in a private, disposable CPU fixture."""
import os,sys,install,tempfile,json,shutil
from patch21 import *
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    install.LAB=Path(tmp)
    e=install.LAB/'tp2-H12-round6-engine-1216';e.mkdir()
    for f in ('map0.bin','map1.bin','refresh9.so','method7'):
        shutil.copyfile(ORIG/f,e/f)
    shutil.copyfile(OLD/'tree20.so',e/'tree7.so')
    (e/'d7.py').write_text(reference())
    (e/'.policy12').write_text(json.dumps({'tree':sha((e/'tree7.so').read_bytes()),'d7':sha((e/'d7.py').read_bytes())}))
    (e/'policy12').write_text('0\n');(e/'STOP').touch()
    (e/'stage13.choice').write_text('{"head":4}')
    (e/'alias14.choice').write_text('9\n')
    for f in ('alias14.py','libalias14.so'):shutil.copyfile(HERE.parents[1]/'draftmath/alias14'/f,e/f)
    sys.argv=['install.py',str(e),'--dry-run']
    install.main()
    assert not (e/'lexicon21.py').exists()
    assert not (e/'d7.py.before21').exists()
    assert (e/'d7.py').read_text()==reference()
    print('dry fixture PASS')
