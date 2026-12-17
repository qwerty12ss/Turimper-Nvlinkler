"""Recompute all headline measurements from local counters. No GPU or saved prompts required."""
import csv,math,json,statistics,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
def read(n):
    with (base/'data'/f'{n}.csv').open() as f:return list(csv.DictReader(f))
def exact(rows):
    for r in rows:
        assert r['n']==r['m']==r['common']==r['positions']==r['same_bits']
        assert all(float(r[k])==0 for k in ('changed_ids','changed_logits','bad_argmax','max_abs','max','mean','p95'))
    return sum(int(r['n']) for r in rows)
def sumby(seq,k):return sum(float(r[k]) for r in seq)
def main():
    sass=json.loads((base/'data/sass.json').read_text())
    assert len(sass['h17'])==4 and sass['h17']==sass['h18']
    assert exact(read('short-kl'))==372
    short=read('short')
    for k,target in [(128,129024),(256,260352),(512,523008)]:
        group=[r for r in short if r['tag'].startswith('s'+str(k)+'-')]
        assert len(group)==8 and group[0]['cached']=='0' and all(int(r['cached'])==target for r in group[1:])
        assert len({r['id_hash'] for r in group})==1 and all(r['image_tokens']=='1024' for r in group)
    clean=read('runs')
    original=read('first')
    audit=read('audit')
    assert len(original)==47 and len(audit)==3*47
    def key(r):return r['project'],r['sid'],r['idx']
    refs={key(r):r for r in original}
    assert len(refs)==47
    for r in clean+audit:
        ref=refs[key(r)]
        assert all(r[k]==ref[k] for k in ('generated','prompt','cached','id_hash','message_hash','prompt_hash','finish'))
        assert r['finish'] in ('stop','tool_calls')
        assert float(r['drafted'])==7*float(r['windows'])
        if r['arm']=='SP':
            assert r['source']==ref['source']
            assert all(float(r[k])==float(ref[k]) for k in ('windows','accepted','drafted'))
    for arm in ['H15','H17','SP']:
        assert {key(r) for r in audit if r['arm']==arm}==set(refs)
    details=read('agent-kl')
    assert len(details)==94 and exact(details)==2*18414
    for arm in ['H17','SP']:
        sub=[r for r in details if ('1'+arm+'-') in r['variant']]
        assert len(sub)==47 and exact(sub)==18414
    for row in read('both'):
        seq=[r for r in clean if r['arm']==row['arm']]
        assert len(seq)==47 and {key(r) for r in seq}==set(refs)
        assert sumby(seq,'generated')==18414
        assert all(int(r['preemptions'].split('.')[0])==0 for r in seq)
        rate=100*sumby(seq,'accepted')/sumby(seq,'drafted')
        speed=(sumby(seq,'generated')-len(seq))/sumby(seq,'decode_s')
        assert math.isclose(rate,float(row['pct'])) and math.isclose(speed,float(row['tps']))
        assert sumby(seq,'windows')==int(row['windows'])
        print(row['arm'],len(seq),'req',row['windows'],'windows',round(rate,3),'%',round(speed,3),'tok/s')
    assert len(read('quality-real1'))==8 and sumby(read('quality-real1'),'detected')==8
    observed=read('executed')
    assert len(observed)==435 and all(r['extra']=='1' and r['mismatches']=='0' for r in observed)
    assert len(read('continuous'))==5
    for row in read('continuous'):
        seq=[r for r in clean if r['arm']==row['arm'] and r['tag'].startswith('r1')]
        assert len(seq)==int(row['n'])==35 and float(row['tokens'])==14461
        assert sumby(seq,'windows')==float(row['windows'])
    six=read('six')
    assert len(six)==24 and exact(read('six-kl'))==47229
    for k in ('256','512'):
        for t in ('guide','print','scene'):
            batch=[r for r in six if r['k']==k and r['task']==t]
            assert len(batch)==4 and len({r['generated'] for r in batch})==1 and all(r['finish']=='stop' for r in batch)
            assert all(int(r['prompt'])==int(k)*1024 and r['image']=='1024' for r in batch)
    total=read('historical-total')
    assert len(total)==3 and all(int(r['n'])==6 and int(r['tok'])==47229 for r in total)
    for r in total:
        table=six if r['engine']=='H18' else read('historical-controls')
        rows=[x for x in table if x['engine']==r['engine'] and x['phase']=='warm']
        assert len(rows)==6 and int(r['windows'])==sumby(rows,'windows')
        assert math.isclose(float(r['tps']),47223/sumby(rows,'decode_s'))
    print('All checks passed')
if __name__=='__main__':main()
