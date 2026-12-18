"""Run after the short tests while the private worker still owns the lease."""

import subprocess
from decode.elastic import resize

resize(m, m.base_slots)

sync()
torch.cuda.empty_cache()
print("GPU check headroom", free(), flush=True)
for path in (
    "test_storage",
    "test_slots",
    "test_512",
    "test_score",
    "test_radix",
    "test_cuda",
):
    log = out / (path + ".log")
    with log.open("w") as dst:
        ret = subprocess.run(
            [sys.executable, path + ".py"],
            cwd=root,
            stdout=dst,
            stderr=subprocess.STDOUT,
        )
    print(path, ret.returncode, log.read_text()[-126:], flush=True)
    ret.check_returncode()
print("GPU checks done", time.strftime("%T"), flush=True)
