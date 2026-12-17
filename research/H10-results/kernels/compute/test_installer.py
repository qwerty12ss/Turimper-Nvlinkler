"""Only CPU tests on private scratch copies. No CUDA import or model calls."""
import os,sys,install,tempfile
from pathlib import Path
from unittest.mock import patch

def run(root, *args):
    with patch.object(sys,'argv',['install.py',str(root),*args]):
        install.main()
def main():
    keys=['mixwrap.py','route75.so','libmixed2.so',install.linear]
    with tempfile.TemporaryDirectory(dir=install.src) as t:
        scratch=Path(t)
        # Mimic cp -al from an independent test fixture to validate inode separation.
        engine=scratch/'H10-engine'
        originals={}
        for key in keys:
            src=scratch/'fixture'/key
            src.parent.mkdir(parents=True,exist_ok=True)
            data=originals[key]=(install.ref/key).read_bytes()
            src.write_bytes(data)
            dst=engine/key;dst.parent.mkdir(parents=True,exist_ok=True)
            os.link(src,dst)
        def select4(name):return ('H9','H9','H9') if name=='H9' else ('heavy_single','heavy','single')
        def select5(op,name):return ('H9',None) if name=='H9' else ('stage1',dict(mode=3))
        with patch.object(install,'get4',select4),patch.object(install,'get5',select5):
            run(engine,'--moe','best')
            assert 'H10.4 captured' in (engine/'mixwrap.py').read_text()
            assert (engine/install.linear).read_bytes()==originals[install.linear]
            run(engine,'--moe','H9','--out','best','--qkvz','best')
            assert (engine/'mixwrap.py').read_bytes()==originals['mixwrap.py']
            assert 'h10_gdn5.maybe' in (engine/install.linear).read_text()
            run(engine,'--moe','best')
            assert 'H10.4 captured' in (engine/'mixwrap.py').read_text()
            assert 'h10_gdn5.maybe' in (engine/install.linear).read_text()
            run(engine,'--rollback')
            assert sorted(p.relative_to(engine).as_posix() for p in engine.rglob('*') if p.is_file())==sorted(keys)
            for key,data in originals.items():
                assert (engine/key).read_bytes()==(scratch/'fixture'/key).read_bytes()==data
    print('H10.4/5 CPU-only installer test OK')
if __name__=='__main__':main()
