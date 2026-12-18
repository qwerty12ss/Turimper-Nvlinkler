"""Restart at map validation with the new long prefill and dynamic memory policy."""
import test_radix
run('experiments/profile/elastic_support.py')
run('experiments/profile/generalization.py')
run('experiments/long/consistency.py')
run('experiments/long/variety.py')
m.prefetch_profile=load_profile(here/'results/documents.json')
m.gather_blocks=0
m.share_min=32
m.share_limit=1024
session.defer_growth=True
session.wave_order=0
session.wave_chunk=6144
session.split_index=True
session.auto_slots=(328,320,344)
session.restore_slots=320
torch.cuda.set_device(0)
import test_slots
test_slots.test()
test_radix.check()
run('experiments/profile/maps.py')
run('experiments/profile/after_maps.py')
