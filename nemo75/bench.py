"""Single-request greedy A/B. Calibration and held-out examples are separate."""

import json
import statistics
import time

from engine import STATE, sync

TRAIN = [
    "Выпиши первые восемь простых чисел через запятую.",
    "Write a short Python function for computing the sum of squares. Return code only.",
    "Назови столицу Италии одним словом.",
    "Translate into English: На улице идёт снег, и дети лепят снеговика.",
    "Explain in two sentences how a compiler handles constant folding.",
]
TEST = [
    "Ответь одним словом. Столица Франции?",
    "What is 17 times 6? Answer only with the number.",
    "Напиши на Python функцию, которая возвращает последний элемент списка. Только код.",
]


def benchmark(session):
    if getattr(session, "residency", None) is not None:
        return benchmark_accelerated(session)
    m = session.model
    output = STATE / "benchmark.json"
    rows = []

    def record(label, task, index, reuse=False):
        m.clear_hist()
        r = session.ask(task, limit=96, reuse=reuse)
        r.update(mode=label, task=index, hit=round(m.hit_rate(), 5))
        rows.append(r)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(
            label,
            index,
            r["decode_tps"],
            r["ttft_ms"],
            r["hit"],
            r["output_tokens"],
            flush=True,
        )
        return r

    def configure(graph, overlap):
        sync()
        if graph and overlap != m.overlap:
            m.lib.capture(int(overlap))
        m.graph = graph
        m.overlap = overlap
        m.reset()
        m.step(1)
        m.reset()
        session.prefix = None

    session.prefix = None
    m.place()
    configure(True, True)
    baseline = [record("unprofiled", q, i) for i, q in enumerate(TEST)]
    m.clear_hist()
    for q in TRAIN:
        session.ask(q, limit=80)
    profile = m.profile()
    t = time.perf_counter()
    m.place(profile)
    print("placement seconds", time.perf_counter() - t)
    for label, graph, parallel in [
        ("graph", True, True),
        ("serial", True, False),
        ("serial", True, False),
        ("graph", True, True),
        ("eager", False, True),
    ]:
        configure(graph, parallel)
        for i, q in enumerate(TEST):
            result = record(label, q, i)
            if result["sha256"] != baseline[i]["sha256"]:
                raise RuntimeError("A/B token mismatch")
    configure(True, True)
    for i, q in enumerate(TEST):
        for label in ("cold", "repeat"):
            if record(label, q, i, True)["sha256"] != baseline[i]["sha256"]:
                raise RuntimeError("cache token mismatch")
    session.prefix = None
    from reference import compare_checkpoint

    check = compare_checkpoint(m)
    (STATE / "checkpoint.json").write_text(json.dumps(check, indent=2))
    print("BOS CPU reference", check, flush=True)
    if not check["cosine"] > 0.99999 or check["top1_torch"] != check["top1_turimper"]:
        raise RuntimeError("CPU and CUDA checkpoint predictions differ")
    # Publish only after every mode has passed. An interrupted write leaves
    # the previous profile usable by the next service launch.
    tmp = STATE / "profile.json.tmp"
    tmp.write_text(json.dumps(profile))
    tmp.replace(STATE / "profile.json")
    summary = {}
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = {
            "decode_tps": round(
                sum(r["output_tokens"] - 1 for r in group)
                * 1000
                / sum(r["decode_ms"] for r in group),
                3,
            ),
            "ttft_ms": round(statistics.mean(r["ttft_ms"] for r in group), 2),
            "hit": round(statistics.mean(r["hit"] for r in group), 4),
        }
    return summary


def benchmark_accelerated(session):
    """Cold, exact hit and ordinary greedy control using the same initial state."""
    from service import Session
    from reference import compare_checkpoint

    rows = []
    for i, task in enumerate(TEST):
        prompt = (
            "Справочные заметки. "
            + ("Ветер стих, и корабль вернулся в порт. " * 325)
            + "\n"
            + task
        )
        session.prefix = None
        digests = []
        for mode in ("cold", "warm", "direct"):
            if mode == "direct":
                session.decode = Session.decode.__get__(session)
            try:
                r = session.ask(prompt, 192, reuse=True)
            finally:
                if mode == "direct":
                    del session.decode
            if r["cached"] != (0 if mode == "cold" else r["input_tokens"]):
                raise RuntimeError("incorrect reuse length")
            r.pop("text")
            digests.append(r["sha256"])
            r.update(mode=mode, task=i)
            rows.append(r)
        if len(set(digests)) != 1:
            raise RuntimeError("greedy token mismatch")
    session.prefix = None
    check = compare_checkpoint(session.model)
    if not check["cosine"] > 0.99999 or check["top1_torch"] != check["top1_turimper"]:
        raise RuntimeError("CPU and CUDA checkpoint predictions differ")
    (STATE / "checkpoint_tp2.json").write_text(json.dumps(check, indent=2))
    (STATE / "benchmark_tp2.json").write_text(json.dumps(rows, indent=2))
    result = {"checkpoint": check}
    for mode in ("cold", "warm", "direct"):
        group = [r for r in rows if r["mode"] == mode]
        dt = sum(r["ttft_ms"] for r in group)
        result[mode] = dict(
            prefill_tps=round(
                sum(r["input_tokens"] - r["cached"] for r in group) * 1000 / dt, 2
            ),
            mean_ttft_ms=round(dt / len(group), 2),
            decode_tps=round(
                1000
                * sum(r["output_tokens"] - 1 for r in group)
                / sum(r["decode_ms"] for r in group),
                2,
            ),
            identical=True,
        )
    return result
