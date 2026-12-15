"""Check recorded H9 data and, optionally, the output of build.sh. No GPU required."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import struct
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
result = here / 'results'
profile = result / 'profile'
sizes = (128, 256, 512)

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=0.00001, rel_tol=0.000001), (actual, expected)

def runtime(root, sass):
    assert Path((root/'runtime').read_text().strip()) == root/'.build'
    for name in ('route75.so', 'stable.so', 'hc75.so', 'libmixed2.so', 'libdelta.so'):
        assert (root/name).stat().st_size
    for source in (here/'src').iterdir():
        if source.suffix in ('.py', '.bin') or source.name == 'method7':
            assert source.read_bytes().strip() == (root/source.name).read_bytes().strip(), source
    for line in (here/'runtime.sha256').read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((root/path).read_bytes()).hexdigest() == digest, path
    for r in rows(profile/'sm75.csv'):
        p = root/(r['module']+'.so')
        assert p.stat().st_size
        if sass:
            asm = subprocess.check_output(['cuobjdump','-sass',str(p)], text=True)
            data = '\n'.join(x for x in asm.splitlines() if '/* 0x' in x).encode()
            assert data and hashlib.sha256(data).hexdigest() == r['sha256'], p
    print('H9 runtime OK, SASS checked =', sass)

def recorded():
    for line in (here/'selected.sha256').read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((here/path).read_bytes()).hexdigest() == digest, path
    for p in here.rglob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    for p in here.rglob('*.md'):
        for link in re.findall(r'\]\(([^)#]+)',p.read_text()):
            if '://' not in link:
                assert (p.parent / link).exists(), (p,link)
    for rank, (lo, hi) in enumerate([(0,98304),(23296,124160)]):
        order = (here/'src'/f'map{rank}.bin').read_bytes()
        assert sorted(struct.unpack(f'<{hi-lo}i',order)) == list(range(lo,hi))
    data = rows(result/'all9.csv')
    assert len(data)==63
    assert len({(r['tag'],r['k']) for r in data})==len(data)
    for tag in ('coldref','coldbest'):
        a = sorted((r for r in data if r['tag']==tag),key=lambda x:int(x['k']))
        assert [int(r['k']) for r in a]==list(sizes)
        assert all(r['cached']=='0' and r['image']=='1024' and r['finish']=='stop' and
                   r['match']=='True' and int(r['prompt'])==int(r['k'])*1024 for r in a)
        def total(key):
            return sum(float(r[key]) for r in a)
        assert [total(k) for k in ('generated','accepted','proposed','windows')]==[3573,2663,6391,913]
        s, = [r for r in rows(result/'routes-summary.csv') if r['mode']==tag]
        close(total('prompt')/total('prefill_s'), float(s['prefill_tps']))
        close((total('generated')-len(a))/total('decode_s'), float(s['decode_tps']))
        close(total('decode_s')*1000/total('windows'), float(s['window_ms']))
        close(100*total('accepted')/total('proposed'), float(s['accepted_pct']))
    logits=launches=steps=0
    for k in sizes:
        d=json.loads((result/f'auditbest-{k}-L.json').read_text())
        assert d['match'] and d['cold_matches_audit'] and d['bitdiff']==0 and d['mean_kl']==d['max_kl']==0
        assert d['positions']==d['common']-1 and d['logits']==248320*d['positions']
        logits+=d['logits']
        r, = [v for v in rows(profile/'instrumented.csv') if int(v['size_k'])==k]
        assert all(r[x]=='True' for x in ('same_token_ids','same_visible_text','same_input','same_image'))
        assert r['cached']=='0' and int(r['generated'])==d['common']
        phase=rows(profile/f'phases{k}.csv')
        bins=rows(profile/f'steps{k}.csv')
        kernels=rows(profile/f'kernels{k}.csv')
        grouped=rows(profile/f'kernel_stages{k}.csv')
        assert {(r0['gpu'],r0['phase']) for r0 in phase}=={(gpu,ph) for gpu in ('3','4') for ph in ('pp','dec')}
        for row in phase:
            def subset(seq):
                return [m for m in seq if (m['gpu'],m['phase'])==(row['gpu'],row['phase'])]
            seq=subset(bins)
            assert len(seq)==int(row['count'])
            if row['phase']=='dec':
                assert len(seq)==int(float(r['windows']))+1
            else:
                assert sum(int(x['n_tokens']) for x in seq)==k*1024
            close(sum(float(x['ms']) for x in seq),float(row['total_ms']))
            count=int(row['total_kernels'])
            assert count==sum(int(x['kernels']) for x in seq)
            for log in (kernels,grouped):
                assert count==sum(int(x['calls']) for x in subset(log))
            launches+=count
            steps+=len(seq)
    assert logits==886502400
    assert len(rows(profile/'ncu.csv'))==24
    assert all(r['dropped']==r['invalid']=='0' for r in rows(profile/'integrity.csv'))
    print('Recorded checks OK',logits,'logits,',steps,'rank steps,',launches,'CUPTI kernel launches including tags')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runtime',type=Path,nargs='?')
    parser.add_argument('--sass',action='store_true',help='check CUDA instruction lines with cuobjdump')
    args=parser.parse_args()
    if args.sass and args.runtime is None:
        parser.error('--sass needs a built H9 directory')
    if not __debug__:
        parser.error('run without -O')
    recorded()
    if args.runtime is not None:
        runtime(args.runtime.resolve(),args.sass)
