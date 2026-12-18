"""End-to-end integration checks on the local Nano server, no extra CUDA contexts."""

import json
import subprocess as sp
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "turimper"


def ask(text, limit, reuse=False, invalid=False):
    cmd = [CLI, "ask", "nano", "-", "--limit", str(limit)]
    if reuse:
        cmd.append("--reuse")
    proc = sp.run(cmd, text=True, input=text, capture_output=True)
    if invalid:
        assert proc.returncode and "exceeds" in proc.stderr, proc
        return
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def main():
    task = (
        "Ключевое слово — янтарь.\n"
        + "Ветер стих. " * 220
        + "\nПовтори только ключевое слово."
    )
    report = {}
    cold = report["cold"] = ask(task, 192, reuse=True)
    repeat = report["repeat"] = ask(task, 192, reuse=True)
    assert cold["input_tokens"] == repeat["cached"] and not cold["cached"]
    assert cold["sha256"] == repeat["sha256"]
    assert "янтарь" in cold["text"].lower()
    other = report["different"] = ask(task.replace("янтарь", "сапфир"), 192, reuse=True)
    assert not other["cached"] and "сапфир" in other["text"].lower()
    # Repeated " x" contributes one ID per copy in this Tekken revision.
    prefix = "Продолжи ряд букв."
    n = ask(prefix + " x", 1)["input_tokens"]
    status = json.loads(sp.check_output([CLI, "status", "nano"], text=True))
    context = status["context"]
    text = prefix + " x" * (context - n)
    bound = ask(text, 1)
    assert bound["input_tokens"] == context - 1
    report["limit"] = bound
    ask(text, 2, invalid=True)
    after = report["reset"] = ask("Вычисли 7 × 8. Выведи только число.", 96)
    assert "56" in after["text"] and not after["cached"]
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
