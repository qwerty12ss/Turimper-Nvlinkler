"""Per-mode weighted decode rate and matched comparisons."""

from pathlib import Path
import json

rows = json.loads((Path(__file__).parents[1] / "dense/panel_end.json").read_text())
common = set.intersection(
    *({r["id"] for r in rows if r["panel"] == j} for j in range(3))
)
print("paired tasks", len(common))
for i in common:
    assert (
        len(
            {
                r[m]["sha256"]
                for r in rows
                if r["id"] == i
                for m in ("cold", "warm", "local", "direct")
                if m in r
            }
        )
        == 1
    )
for panel in (0, 1, 2):
    for mode in ("cold", "warm", "local", "direct"):
        g = [
            r[mode]
            for r in rows
            if r["panel"] == panel and r["id"] in common and mode in r
        ]
        if not g:
            continue
        tok = sum(a["output_tokens"] - 1 for a in g)
        sec = sum(a["decode_ms"] for a in g) / 1000
        print(
            panel,
            mode,
            len(g),
            round(tok / sec, 2),
            min(a["decode_tps"] for a in g),
            sum(a.get("lookup", 0) for a in g),
            sum(a.get("found", 0) for a in g),
        )
