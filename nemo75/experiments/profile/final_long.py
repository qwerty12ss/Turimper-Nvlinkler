run("experiments/profile/export_current.py")
from experiments.sparse.bench import compare as compare_sparse
from experiments.sparse.warp import measure as measure_warp
from experiments.sparse.permute import profile_panels
import traceback
for candidate,args in [(compare_sparse,()),(measure_warp,(m,)),(profile_panels,(m,))]:
    sync()
    torch.cuda.empty_cache()
    try:
        candidate(*args)
    except AssertionError:
        print("candidate rejected",candidate.__name__,flush=True)
        traceback.print_exc()
    sync()
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    cache.check(True)
series_limit=continuity(session,'final262')
assert not any(r['different'] for r in series_limit.values())
assert all(r['sha256']==json.loads((here/'experiments/long/packed262.json').read_text())[name]['sha256'] for name,r in series_limit.items())
run('experiments/long/window_suite.py')
trace_prefix(session,"current_long")
run("experiments/long/extra_waves.py")
