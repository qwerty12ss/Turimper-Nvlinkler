"""One real-engine campaign per process. No network endpoints."""
from pathlib import Path
import sys
__file__=str(Path(__file__).with_name('worker.py'))
exec(compile(Path(__file__).read_text(),__file__,'exec'))
run('experiments/profile/integrated.py')
run('experiments/long/replay.py')
run('experiments/long/trace_live.py')
run('experiments/long/garden.py')
run('experiments/profile/warm.py')
for script in sys.argv[1:]:
    print('start',script,time.strftime('%T'),flush=True)
    run(script)
    cache.check(True)
    print('end',script,time.strftime('%T'),flush=True)
