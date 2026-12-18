"""Restrict a continuous trace to the interior of a particular logged decode."""

from pathlib import Path
import sqlite3, json, sys

root = Path.home() / ".local/state/nemo75/prof"
tag, filename, size, index = sys.argv[1:]
db = sqlite3.connect(str(root / (tag + ".sqlite")))
epoch = db.execute("select * from TARGET_INFO_SESSION_START_TIME").fetchone()[0] / 1e9
row = next(
    r
    for r in json.loads(Path(filename).read_text())
    if r["length"] == int(size) and r["id"] == int(index)
)
result = {}
for mode in ("cold", "warm"):
    # Wall timestamps from the log reader (poll period 80 ms). Trim client
    # overhead, file I/O and phase boundaries from both ends.
    end = float((root / (tag + "." + mode)).read_text()) - epoch
    begin = end - row[mode]["decode_ms"] / 1000
    bounds = (round((begin + 0.6) * 1e9), round((end - 0.6) * 1e9))
    group = result[mode] = {}
    for gpu in (3, 4):
        tid = db.execute(
            "select min(typeId) from GPU_METRICS where (typeId&255)=?", (gpu,)
        ).fetchone()[0]
        args = (tid, *bounds)
        rows = [
            t[0]
            for t in db.execute(
                "select distinct timestamp from GPU_METRICS where typeId=? and timestamp between ? and ? order by timestamp",
                args,
            )
        ]
        # The profiler may end before a long generation. Report both
        # actual coverage and the interval in the original trace.
        assert len(rows) > 20 and rows[-1] - rows[0] > 1e9
        info = group[gpu] = dict(
            partial=rows[0] - bounds[0] > 2e8 or bounds[1] - rows[-1] > 2e8,
            start_s=rows[0] / 1e9,
            end_s=rows[-1] / 1e9,
            samples=len(rows),
            duration=(rows[-1] - rows[0]) / 1e9,
            max_gap_ms=max(b - a for a, b in zip(rows, rows[1:])) / 1e6,
        )
        for n, v in db.execute(
            "select m.metricName,avg(v.value) from GPU_METRICS v join TARGET_INFO_GPU_METRICS m using(typeId,metricId) where v.typeId=? and timestamp between ? and ? and metricId in (2,7,8,9,16,18,22,23,25,27,29,31,32,33) group by m.metricName",
            args,
        ):
            info[n] = round(v, 3)
print(json.dumps(result, indent=2))
