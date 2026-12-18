"""Measure the unmodified serving path with NVML sampled by nvidia-smi."""
import subprocess as sp
import json
import time
from pathlib import Path
import statistics
import csv

HERE = Path(__file__).resolve().parent
CLI = HERE.parents[2] / "turimper"
stats = "index,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw"
cases = {
    "prefill": ("Повторяй слово «тест» до конца ответа. " * 120, 1),
    "decode": ("Выведи целые числа от 1 до 500 в порядке возрастания, каждое с новой строки.", 640),
}
measurements = {}
for k,(task,limit) in cases.items():
    samples = HERE / (k + ".csv")
    with samples.open("w") as f:
        p = sp.Popen(["nvidia-smi","-i","3,4","--query-gpu="+stats,"--format=csv,noheader,nounits","-lms","250"],stdout=f)
        try:
            a = time.perf_counter()
            result = json.loads(sp.check_output([CLI,"ask","nano",task,"--limit",str(limit)]))
            result["wall"] = time.perf_counter()-a
        finally:
            p.terminate()
            p.wait()
    result.pop('text')
    result["input_tps"] = round(1000*result["input_tokens"]/result["ttft_ms"],2)
    rows = list(csv.reader(samples.read_text().splitlines()))[6:-4]
    for i in ("3","4"):
        gpu=[row for row in rows if row[0]==i]
        result[i] = {name:round(statistics.mean(map(float, col)),2) for name,col in zip(stats.split(','),zip(*gpu))}
    measurements[k] = result
    print(k,result,flush=True)
    (HERE/"baseline.json").write_text(json.dumps(measurements,indent=2))
