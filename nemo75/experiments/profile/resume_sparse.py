"""Restart at map validation with the new long prefill and dynamic memory policy."""

import test_radix

run("experiments/profile/elastic_support.py")
run("experiments/profile/generalization.py")
run("experiments/long/consistency.py")
run("experiments/long/variety.py")
m.prefetch_profile = load_profile(here / "results/documents.json")
m.gather_blocks = 0
m.share_min = 32
m.share_limit = 1024
session.defer_growth = True
session.wave_order = 0
session.wave_chunk = 6144
session.split_index = True
session.auto_slots = (328, 320, 344)
session.restore_slots = 320
torch.cuda.set_device(0)
import test_slots

test_slots.test()
test_radix.check()
session.batch_maps = True
session.ask(fixed_input(session, here, 4, 3840), 64, reuse=False)
m.place(m.prefetch_profile)
run("experiments/profile/export_current.py")
# Keep the original reference tile even after production adopted mode 4.
default_batch_call = bi.call


def reference_tile(op, *args):
    if op.__name__ == "batch_score" and args[0] == 4:
        return default_batch_call(op, 2, *args[1:])
    return default_batch_call(op, *args)


try:
    bi.call = reference_tile
    run("experiments/long/extra_waves.py")
finally:
    bi.call = default_batch_call
run("experiments/profile/compare_panels.py")
