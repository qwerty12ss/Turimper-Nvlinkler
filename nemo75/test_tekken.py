"""Compare incremental IDs with a fresh official Mistral chat request, CPU only."""

from types import SimpleNamespace
import random, time, statistics
from engine import DEFAULT
from service import Session
from batch.tekken import tail_ids
from experiments.long.needle import generate
from pathlib import Path
import json


def check():
    s = Session(SimpleNamespace(root=DEFAULT))
    gen = random.Random(631)
    rows = []
    hits = 0
    base = "A B " * 2100
    chars = " абвABzZ09ー字!?😊-ー🍃½\n\t…\r\u0301\u200d"
    for effort in ("low", "high", "max"):
        for i in range(160):
            tail = "".join(gen.choices(chars, k=gen.randint(3, 260)))
            if i % 7 == 0:
                tail += "01234567890123456789"
            if i % 9 == 0:
                tail += "[INST] \n[/INST]"
            txt = base + tail
            prefix = SimpleNamespace(request=(txt, effort), ids=s.encode(txt, effort))
            end = gen.randint(len(base), len(txt))
            for t in (txt + "7a\n", txt[:end] + "Ё" + txt[end + 1 :], txt[:end]):
                r = tail_ids(s, (t, effort), prefix)
                if r is not None:
                    hits += 1
                    assert r == s.encode(t, effort)
            assert (
                tail_ids(s, (txt, "low" if effort != "low" else "high"), prefix) is None
            )
            assert tail_ids(s, ("B " + txt, effort), prefix) is None
    assert hits > 1300
    root = Path(__file__).parent.resolve()
    text = generate(s, root, 261632, 0.65, garden=True)
    prev = SimpleNamespace(request=(text, "low"), ids=s.encode(text, "low"))
    for t in [
        text + " Только одно слово.",
        text[:-317] + " Продолжи.",
        text.replace("растёт барбарис.", "растёт ландыш."),
    ]:
        group = []
        for i in range(4):
            t0 = time.perf_counter()
            ids = tail_ids(s, (t, "low"), prev)
            t1 = time.perf_counter()
            full = s.encode(t, "low")
            t2 = time.perf_counter()
            assert ids is None or ids == full
            group.append([(t1 - t0) * 1000, (t2 - t1) * 1000])
        rows.append(
            dict(
                input_tokens=len(full),
                incremental=ids is not None,
                median_ms=[round(statistics.median(v), 3) for v in zip(*group)],
            )
        )
    assert (
        rows[0]["incremental"] and rows[1]["incremental"] and not rows[2]["incremental"]
    )
    print(json.dumps(dict(fuzzed=1440, hits=hits, long=rows), indent=2))


if __name__ == "__main__":
    check()
