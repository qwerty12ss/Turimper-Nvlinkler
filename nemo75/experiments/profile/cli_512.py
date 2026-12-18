"""One real 512K client run with three independent retrieval probes and a boundary check."""

import hashlib
import json
from pathlib import Path
import subprocess as sp
import time

from live import request, root, Session, MistralTokenizer, DEFAULT, cli
from experiments.long.needle import generate

LIMIT = 524288
words = ("барбарис", "самоцвет", "черника")
codes = ("Риф-93", "Скат-46", "Маяк-71")


def build(s, n):
    question = "\nКонец материалов. Назови по порядку кодовые слова из архивных карточек Риф-93, Скат-46 и Маяк-71. Выведи только три слова через запятую."
    source = generate(s, root, n - 200, 0.5, task=("", ""))
    parts = [int(len(source) * p) for p in (0.03, 0.55, 0.965)]
    offsets = []
    for j in reversed(range(3)):
        k = source.index(" ", parts[j])
        clue = f"\nАрхивная карточка {codes[j]}. Кодовое слово — {words[j]}.\n"
        source = source[:k] + clue + source[k:]
    for code in codes:
        offsets.append(len(s.encode(source[: source.index(code)], "low")) - 1)
    extra = n - len(s.encode(source + question, "low"))
    assert extra > 0
    text = source + " x" * extra + question
    assert len(s.encode(text, "low")) == n
    return text, offsets


def run():
    doc = Session.__new__(Session)
    doc.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    n = LIMIT - 1024
    prompt, offsets = build(doc, n)
    out = Path(__file__).with_name("cli_512.json")
    data = dict(input_hash=hashlib.sha256(prompt.encode()).hexdigest(), clues=offsets)

    def save():
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def ask(tag, text, limit):
        print("start", tag, time.strftime("%T"), flush=True)
        r = request(text, limit, refresh=tag == "cold")
        data[tag] = r
        print(
            tag,
            r["input_tokens"],
            r["cached"],
            r["ttft_ms"],
            r["prefill_tps"],
            r["output_tokens"],
            r["decode_tps"],
            r["finish"],
            r["text"][:150],
            time.strftime("%T"),
            flush=True,
        )
        save()
        return r

    def status():
        return json.loads(sp.check_output([cli, "status", "nano"], text=True))

    for _ in range(160):
        if status()["state"] == "ready":
            break
        time.sleep(1)
    data["initial"] = status()
    assert data["initial"]["context"] == LIMIT
    print("clues", offsets, flush=True)
    cold = ask("cold", prompt, 1024)
    assert cold["input_tokens"] == n and cold["cached"] == 0
    data["full"] = status()
    answer = cold["text"].lower()
    data["in_order"] = all(w in answer for w in words) and [
        answer.index(w) for w in words
    ] == sorted(answer.index(w) for w in words)
    warm = ask("warm", prompt, 1024)
    assert warm["cached"] == n and cold["sha256"] == warm["sha256"]
    end = prompt + " x" * 1023
    assert len(doc.encode(end, "low")) == LIMIT - 1
    bound = ask("last", end, 1)
    assert 0 < bound["cached"] < bound["input_tokens"] == LIMIT - 1
    try:
        request(end, 2)
    except RuntimeError as err:
        assert "exceeds" in str(err)
        data["overflow"] = str(err).strip()
    else:
        raise AssertionError("overflow accepted")
    reset = ask("reset", "Вычисли 7 × 8. Выведи только число.", 128)
    assert not reset["cached"] and "56" in reset["text"]
    data["final"] = status()
    save()
    print("finished", data["in_order"], data["overflow"], flush=True)


if __name__ == "__main__":
    run()
