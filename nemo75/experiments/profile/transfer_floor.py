"""Per-rank bytes at 256 tokens, assuming the whole expert is gathered on a miss."""

import json
from pathlib import Path
import numpy as np
from doc_report import decide, candidates, split_counts, state

# The two GPUs gather in parallel. Each rank needs W1 and W2 with half of
# 4096 channels. Scales stay on device. No compression, reuse, or CPU work.
unit = 2 * 768 * 2048 // 2
data = np.load(state / "prefill_cal.npz")
valid = data["family"] >= 4
short = data["counts"][valid, 0]
active = short > 0
train = (data["counts"][~valid, 0] > 0).mean(0)
score = candidates(data, 8)
priority = train + 0.001 * np.log1p(data["prior"])
result = []
for slots in (304, 320, 328, 344, 352, 368, 384, 400, 416):
    cap = split_counts(data["prior"], slots)
    for name, p in [("doc8", score), ("initial", priority)]:
        misses = active & ~decide(p, cap)
        total = misses.sum((1, 2))
        one = (misses & (short == 1)).sum((1, 2))
        row = dict(
            slots=slots,
            model=name,
            samples=int(valid.sum()),
            missing_mean=round(total.mean(), 2),
            worst=int(total.max()),
            single_use=round(one.mean(), 2),
            bytes_per_rank=round(total.mean() * unit),
            extra_vram_mib=(slots - 344) * 28 * unit // 2**20,
        )
        for rate in (12, 16):
            ms = total * unit / (rate * 1e6)
            row[str(rate)] = dict(
                mean_ms=round(ms.mean(), 2),
                worst_ms=round(ms.max(), 2),
                above_128ms=int((ms > 128).sum()),
            )
        result.append(row)
        if slots in (344, 368, 384):
            print(row)
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
