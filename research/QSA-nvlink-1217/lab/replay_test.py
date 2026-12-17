"""Reproduce the portable CPU-only checks from a fresh extraction of this report."""
import tempfile,hashlib,zipfile,subprocess,sys
from pathlib import Path
src=Path(__file__).resolve().parents[1]
def main():
    with tempfile.TemporaryDirectory(prefix='qnv-validate-') as tmp:
        base=Path(tmp)
        with zipfile.ZipFile(src.with_suffix('.zip')) as z:
            assert not z.testzip()
            assert all((base/p).resolve().is_relative_to(base.resolve()) for p in z.namelist())
            z.extractall(base)
        manifest=(base/'SHA256SUMS').read_text().splitlines()
        for row in manifest:
            h,p=row.split('  ',1)
            assert hashlib.sha256((base/p).read_bytes()).hexdigest()==h
        copy=base/src.name
        def run(script):
            subprocess.run([sys.executable,'-B',str(copy/'lab'/script)],cwd=copy,check=True,stdout=subprocess.PIPE)
        run('aggregate.py')
        run('verify_primary.py')
        run('verify_tables.py')
        run('first_digest.py')
        run('cache_and_acceptance.py')
        if '--numpy' in sys.argv:
            run('verify_intervals.py')
            run('kl_controls.py')
        for script,result in [('permutation.py','summary/permutation.csv'),('serial.py','summary/serial.csv'),('window_cost.py','summary/window_cost.csv'),('symmetric.py','summary/symmetric.csv'),('counter_pairs.py','summary/counter_pairs.csv'),('reference.py','summary/reference.csv'),('layers.py','summary/layer_choice.csv'),('page.py','NVLink.html')]:
            before=(copy/result).read_bytes()
            run(script)
            assert before==(copy/result).read_bytes(),script
        subprocess.run(['node',str(copy/'lab/page-test.js'),str(copy/'NVLink.html')],cwd=copy,check=True)
        for row in manifest:
            h,p=row.split('  ',1)
            assert hashlib.sha256((base/p).read_bytes()).hexdigest()==h,p
        print('Replay OK',len(manifest),'hashes before and after independent recomputation')
if __name__=='__main__':main()
