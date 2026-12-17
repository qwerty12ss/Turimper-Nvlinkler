from pathlib import Path
import os, cProfile
root=Path(__file__).parent
def measure(call, name, *args):
    if not (root/'profile15').exists():
        return call(*args)
    p=cProfile.Profile()
    try: return p.runcall(call, *args)
    finally: p.dump_stats(str(root/(name+str(os.getpid())+'.pstats')))
