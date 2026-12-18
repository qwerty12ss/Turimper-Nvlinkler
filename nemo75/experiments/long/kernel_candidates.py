import test_radix
from experiments.long.score_shapes import shapes
session.prefix=None
sync()
torch.cuda.empty_cache()
torch.cuda.set_device(0)
sparse_times=test_radix.check(True)
score_times=shapes()
sync()
torch.cuda.empty_cache()
