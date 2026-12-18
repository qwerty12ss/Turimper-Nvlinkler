"""Whole compiled production path. Exercise seams before longer workloads."""
import test_storage
import reference
from experiments.long.variety import context_question
test_storage.test_roundtrip()
assert m.compact==31 and m.base_slots==312
run('experiments/profile/elastic_support.py')
run('experiments/profile/generalization.py')
run('experiments/long/consistency.py')
run('experiments/long/variety.py')
m.prefetch_profile=load_profile(here/'results/documents.json')
m.gather_blocks=0
session.defer_growth=True
session.wave_order=0
session.split_index=True
session.auto_slots=(328,320,344)
m.share_limit=0
m.place(m.prefetch_profile)
for width in (2,3):
    for base in (0,2051):
        cache.before_prefill()
        check_win(m,v,n=width,base=base)
        cache.check(True)
session.prefix=None
check=reference.compare_checkpoint(m)
print('BOS',check,flush=True)
assert check['cosine']>0.99999 and check['top1_torch']==check['top1_turimper']
(here/'experiments/dense/checkpoint.json').write_text(json.dumps(check,indent=2))
session.ask(fixed_input(session,here,4,3840),64,reuse=False)
r4=continuity(session,'packed4',size=3584)
assert not any(r['different'] for r in r4.values())
assert all(r['sha256']==json.loads((here/'experiments/long/norm4.json').read_text())[name]['sha256'] for name,r in r4.items())
run('experiments/profile/packed_share.py')
run('experiments/profile/release_after.py')
