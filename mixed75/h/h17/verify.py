"""Recompute the acceptance measurements with Python's standard library."""
from pathlib import Path
import csv,hashlib,math,json
from src.render import render

here=Path(__file__).resolve().parent
def read(n):
    with (here/'data'/f'{n}.csv').open() as f:
        return list(csv.DictReader(f))

def exact(rows):
    for r in rows:
        assert r['n']==r['m']==r['common']==r['positions']==r['same_bits']
        assert all(float(r[k])==0 for k in ('changed_ids','changed_logits','bad_argmax','max_abs','max','mean','p95'))
    return sum(int(r['n']) for r in rows)

def report():
    fixed=json.loads((here/'inputs.json').read_text())
    assert hashlib.sha256((here/'src/all_0_3.npy').read_bytes()).hexdigest()==fixed['weights_sha256']
    cu=render(here.parent/'h12/cuda/policy/witness/span')
    assert hashlib.sha256(cu.encode()).hexdigest()==fixed['generated_sha256']
    short=read('direct-kl')
    assert len(short)==6 and exact(short)==372
    for k in ('128','256','512'):
        cold=[r for r in read('cold') if r['k']==k]
        regular=[r for r in read('direct-short') if r['k']==k]
        assert len(cold)==4 and len(regular)==7
        assert all(r['answer_ok']=='True' for r in cold+regular)
        assert len({r['id_hash'] for r in cold+regular})==1
        assert cold[0]['cached']==regular[0]['cached']=='0'
        assert len({r['cached'] for r in cold[1:]+regular[1:]})==1 and int(cold[1]['cached'])>0
        assert len({r['windows'] for r in cold+regular if r['phase']=='live3'})==1
    sessions=read('sessions')
    assert len(sessions)==11
    for r in sessions:
        assert r['input_equal']==r['output_equal']=='True'
        valid=r['test'] in ('first_a','again_a','first_b','return_a','other_user','return_b')
        reuse=r['test'] in ('again_a','return_a','return_b')
        assert bool(int(r['enabled']))==valid
        assert bool(int(r['covered']))==reuse
        if valid:assert bool(int(r['cached']))==reuse
    table=read('six')
    kl=read('six-kl')
    assert len(kl)==6 and exact(kl)==47229 and len(table)==30
    pairs=[]
    for k in (256,512):
        for task in ('guide','print','scene'):
            rows=[r for r in table if int(r['k'])==k and r['task']==task]
            tags={r['engine']+'-'+r['phase'] for r in rows}
            assert len(rows)==len(tags)==5 and 'H15-cold' in tags
            assert len({(r['generated'],r['reasoning_tokens']) for r in rows})==1
            q,=[r for r in kl if r['ref']==f'H15-{k}-{task}-audit']
            assert q['variant']==f'H17-{k}-{task}-audit' and q['n']==rows[0]['generated']
            for r in rows:
                assert r['finish']=='stop' and int(r['image'])==1024 and int(r['prompt'])==1024*k
                if r['phase']=='cold':
                    assert r['cached']=='0'
                else:
                    assert int(r['cached'])=={256:260352,512:523008}[k] and r['quick']==r['repair']=='2' and int(r['hit'])>0
                assert math.isclose(7*float(r['windows']),float(r['proposed']))
                assert math.isclose(100*float(r['accepted'])/float(r['proposed']),float(r['accepted_pct']))
                assert math.isclose(float(r['window_ms']),1000*float(r['decode_s'])/float(r['windows']))
            a,b=sorted([r for r in rows if r['phase']=='warm'],key=lambda x:x['engine'])
            for row in (a,b):
                audit,=[r for r in rows if r['engine']==row['engine'] and r['phase']=='audit']
                assert row['windows']==audit['windows'] and row['accepted']==audit['accepted']
            pairs.append((a,b))
            print(k,task,'%.3f%%'%(100*(float(b['decode_tps'])/float(a['decode_tps'])-1)))
    for i,version in enumerate(('H15','H17')):
        def total(key):return sum(float(pair[i][key]) for pair in pairs)
        assert total('generated')==47229
        print(version,'%.4f tok/s'%((total('generated')-6)/total('decode_s')),
              '%.4f ms'%(total('decode_s')*1000/total('windows')),
              '%.4f%%'%(100*total('accepted')/total('proposed')),
              '%.4f s'%total('wall_s'))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    report()
