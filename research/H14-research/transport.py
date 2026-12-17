"""Offline estimate of returning prompt IDs. No network, server, GPU or writes."""
import gzip
import json
import sys
import time
from pathlib import Path
from statistics import median

import pydantic
import requests


class Role(pydantic.BaseModel):
    # Mirror the list field and serializer, simplify constant metadata.
    id: str = "sample"
    model: str = "sample"
    choices: list[dict]
    prompt_token_ids: list[int] | None = None
    prompt_text: str | None = None


def measure(ids):
    start = time.perf_counter_ns()
    role = Role(choices=[dict(index=0, delta=dict(role="assistant", content=""))],
                prompt_token_ids=ids, prompt_text=None)
    wire = ("data: " + role.model_dump_json(exclude_unset=True, exclude_none=False)
            + "\n\n").encode()
    sent = time.perf_counter_ns()
    # In-memory HTTP chunk, consumed in 64 KiB pieces via requests.iter_lines.
    tail = b'data: {"choices":[{"token_ids":[7]}]}\n\n'
    response = requests.Response()
    response._content = wire + tail
    response._content_consumed = True
    got = None
    for line in response.iter_lines(chunk_size=65536):
        if not line.startswith(b"data:"):
            continue
        if got is None:
            first = time.perf_counter_ns()
            got = json.loads(line[5:])
            parsed = time.perf_counter_ns()
        else:
            token = time.perf_counter_ns()
            break
    assert got["prompt_token_ids"] == ids
    return (len(wire), (sent-start)/1e6, (first-sent)/1e6,
            (parsed-first)/1e6, (token-start)/1e6)


def sample(k):
    if "--archive" not in sys.argv:
        # Standalone approximation using a mix of decimal lengths.
        return ([1, 15, 243, 368, 5319, 2811, 36721, 174691] * (k*128))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "H11-tests/apc"))
    from inputs import ARCHIVE, Case, Data, judge, mat
    data = Data()
    job = Case("fox", "F", judge, "high")
    if k > 128:
        name = "256.diffedit.txt.gz" if k == 256 else "512.jsonedit.txt.gz"
        text = gzip.decompress((ARCHIVE / name).read_bytes()).decode()
        enc = mat.encoding()
        prefix = enc.encode_ordinary(text)
        original = data.pre
        expected = 261036 if k == 256 else 523180
        target = expected + 1023
        n = target - len(data.render(job)[0])
        for _ in range(7):
            data.pre = enc.decode(prefix[:n], errors="ignore") + "\n" + original
            diff = target - len(data.render(job)[0])
            if not diff:
                break
            n += diff
        assert abs(diff) < 4
    return data.render(job)[0]


if __name__ == "__main__":
    print("Pydantic", pydantic.__version__, "Requests", requests.__version__)
    print("k,IDs,bytes,encode_ms,frame_ms,parse_ms,total_ms,total_delta_ms")
    for k in (128, 256, 512):
        ids = sample(k)
        measure(ids)
        rows, delta = [], []
        for i in range(11):
            if i % 2:
                off, on = measure(None), measure(ids)
            else:
                on, off = measure(ids), measure(None)
            rows.append(on)
            delta.append(on[-1] - off[-1])
        print(k, len(ids), *(round(median(c), 3) for c in zip(*rows)),
              round(median(delta), 3), sep=",", flush=True)
