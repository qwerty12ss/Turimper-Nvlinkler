"""Generate the README chart from the paired server audit. Pillow + DejaVu Sans."""

from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
from results import stats

lab = Path(__file__).parent
rows = json.loads((lab / "checked.json").read_text())
short, long = (rows[k]["decode"] for k in ("short+repeat", "long+extra"))
assert [r["cost5"]["calls"] for r in (short, long)] == [16, 6]
S = 2
W, H = 1600, 1532
bg = "#0b131e"
fg = "#f3f7fc"
muted = "#a9bed2"
line = "#2b3d51"
teal = "#56e5bd"
orange = "#ffb567"
ink = "#121f30"
im = Image.new("RGB", (W * S, H * S), bg)
draw = ImageDraw.Draw(im)


def text(x, y, string, size, color=fg, bold=False, anchor="lm"):
    font = ImageFont.truetype(
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size * S
    )
    draw.text((x * S, y * S), string, font=font, fill=color, anchor=anchor)


def rect(x, y, r, b, fill, rad=0):
    draw.rounded_rectangle((x * S, y * S, r * S, b * S), rad * S, fill)


def path(points, c, w=2):
    draw.line(
        [(round(x * S), round(y * S)) for x, y in points],
        fill=c,
        width=w * S,
        joint="curve",
    )


def dot(x, y, c, r=9):
    draw.ellipse(
        ((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S),
        fill=bg,
        outline=c,
        width=5 * S,
    )


def fmt(v, k=1):
    return f"{v:,.{k}f}".replace(",", " ").replace(".", ",")


for j, h in enumerate([20, 34, 26, 42]):
    rect(59 + j * 12, 76 - h, 66 + j * 12, 76, teal, 3)
text(121, 57, "TURIMPER", 29, teal, True)
text(
    1540,
    58,
    "SM75    /    2 × RTX 2080 Ti 22 ГиБ    /    NVLink",
    26,
    muted,
    False,
    "rm",
)
text(56, 141, "NemoChonk Nano 95B-A7B", 56, fg, True)
text(1540, 146, "MXFP4", 37, fg, True, "rm")
path([(60, 207), (1540, 207)], line)
text(60, 265, "Декод, токенов/с", 34, fg, True)
text(1110, 265, "Холодный префил", 33, fg, True)
for x, col, label in [
    (63, teal, "3 840 входных ID"),
    (511, orange, "520 192 входных ID"),
]:
    path([(x, 332), (x + 50, 332)], col, 5)
    dot(x + 25, 332, col, 9)
    text(x + 67, 332, label, 27, col, True)


def ypos(v):
    return round(747 - (v - 100) * 7.0)


for v in range(100, 151, 10):
    y = ypos(v)
    text(120, y, str(v), 24, muted, False, "rm")
    path([(144, y), (1018, y)], line, 2 if v == 100 else 1)
for j in range(5):
    x = 199 + 190 * j
    text(x, 786, str(j + 1), 28, fg, True, "mm")
for series, col, offset in [(short, teal, -38), (long, orange, 39)]:
    points = [
        (199 + j * 190, ypos(series["cost" + str(j + 1)]["decode_tps"]))
        for j in range(5)
    ]
    path(points, col, 5)
    for j, (x, y) in enumerate(points):
        dot(x, y, col, 11)
        rect(x - 52, y + offset - 17, x + 52, y + offset + 17, bg, 6)
        text(
            x,
            y + offset,
            fmt(series["cost" + str(j + 1)]["decode_tps"]),
            29,
            col,
            True,
            "mm",
        )
text(578, 840, "Максимум кандидатов MTP в окне", 26, muted, False, "mm")
for y, key, c, label in [
    (313, "short+repeat", teal, "3 840 ID  ·  16 запросов"),
    (586, "long+extra", orange, "520 192 ID  ·  6 запросов"),
]:
    row = rows[key]
    rect(1090, y, 1542, y + 250, ink, 23)
    text(1120, y + 43, label, 25, c, True)
    text(1117, y + 119, fmt(row["cold_tps"], 0), 61, fg, True)
    text(1510, y + 126, "токенов/с", 26, muted, False, "rm")
    path([(1120, y + 171), (1512, y + 171)], line, 1)
    text(1120, y + 210, "Повтор до 1-го ID", 23, muted)
    text(
        1512,
        y + 210,
        fmt(row["decode"]["cost5"]["ttft_median"], 2) + " мс",
        25,
        fg,
        True,
        "rm",
    )
path([(60, 879), (1540, 879)], line, 1)
text(60, 936, "Холодный префил, токенов/с", 34, fg, True)
text(1540, 936, "Длина входа в токенах  /  без кэша префикса", 24, muted, False, "rm")

# Separate runs by context length. Each category is a measurement,
# so adjacent samples are equally spaced even when input lengths differ.
samples = json.loads((lab / "lengths_summary.json").read_text())
middle = json.loads((lab / "service_mid.json").read_text())
rates = {
    r["n"]: r["cold_tps"] for r in samples if r["n"] in (256, 512, 768, 1024, 2048)
}
rates[3840] = rows["short+repeat"]["cold_tps"]
rates.update({r["n"]: 1000 * r["n"] / r["direct"]["ttft_ms"] for r in middle})
rates[520192] = rows["long+extra"]["cold_tps"]
assert len(rates) == 11
blue = "#97bdff"


def height(v):
    return round(1325 - 0.063 * v)


for v in range(0, 5001, 1000):
    y = height(v)
    text(138, y, fmt(v, 0), 23, muted, False, "rm")
    if v == 2000:
        for x in range(160, 1532, 24):
            path([(x, y), (x + 12, y)], "#6687ab", 2)
    else:
        path([(160, y), (1542, y)], line, 2 if v == 0 else 1)
pts = [(206 + 127 * i, height(val)) for i, (n, val) in enumerate(sorted(rates.items()))]
path(pts, blue, 5)
for (x, y), (n, val) in zip(pts, sorted(rates.items())):
    clr = teal if n == 3840 else orange if n == 520192 else blue
    dot(x, y, clr, 10)
    text(x, 1362, fmt(n, 0), 22, clr if clr != blue else fg, True, "mm")
    rect(x - 47, y - 55, x + 47, y - 21, bg, 5)
    text(x, y - 38, fmt(val, 0), 26, clr, True, "mm")
text(
    60,
    1420,
    "До 2 048 — два задания на длину, на 3 840 — 16 запусков, далее по одному, на 520 192 — шесть.",
    23,
    muted,
)
path([(60, 1460), (1540, 1460)], line, 1)
text(
    60,
    1496,
    "Декод включает рассуждения. Время повтора измерено при полном кэше и пределе 5.",
    23,
    muted,
)
text(1540, 1496, "18.12.2026", 23, muted, False, "rm")
im = im.resize((W, H), Image.Resampling.LANCZOS)
im.save(lab / "speed.png", optimize=True)

# Standalone MTP chart shares the original header, plot, and footnote.
mtp = Image.new("RGB", (W, 956), bg)
mtp.paste(im.crop((0, 0, W, 880)))
mtp.paste(im.crop((0, 1456, W, H)), (0, 880))
mtp.save(lab / "mtp.png", optimize=True)

# Include all tested lengths, using the larger sample at 3840.
header = im.crop((0, 0, W, 209))
im = Image.new("RGB", (W * S, 1550 * S), bg)
draw = ImageDraw.Draw(im)
rates = {**{r["n"]: r["cold_tps"] for r in samples}, **rates}
rates[523776] = rows["boundary"]["cold_tps"]
assert len(rates) == 16
text(60, 264, "Холодный префил, токенов/с", 36, fg, True)
text(1540, 264, "Входные токены  /  без кэша префикса", 26, muted, False, "rm")
for v in range(0, 5001, 1000):
    y = 714 - 0.076 * v
    text(122, y, fmt(v, 0), 23, muted, False, "rm")
    if v == 2000:
        for x in range(143, 1532, 24):
            path([(x, y), (x + 12, y)], "#6687ab", 2)
    else:
        path([(143, y), (1542, y)], line, 2 if v == 0 else 1)
pts = [(166 + 89 * i, 714 - 0.076 * val) for i, (_, val) in enumerate(sorted(rates.items()))]
path(pts, blue, 5)
for (x, y), (n, val) in zip(pts, sorted(rates.items())):
    clr = teal if n == 3840 else orange if n == 520192 else blue
    dot(x, y, clr, 10)
    text(x, 754, str(n) if n >= 100000 else fmt(n, 0), 18, clr if clr != blue else fg, True, "mm")
    rect(x - 43, y - 53, x + 43, y - 19, bg, 5)
    text(x, y - 36, fmt(val, 0), 24, clr, True, "mm")
path([(60, 801), (1540, 801)], line, 1)

# Pair the warm cost-5 replays with the same prompts used for cold prefill.
groups = {}
for r in json.loads((lab / "lengths.json").read_text()):
    if r["n"] != 3840:
        assert r["cold"]["sha256"] == r["warm"]["sha256"]
        groups.setdefault(r["n"], []).append(r["warm"])
for r in middle:
    run, = (v for v in r["runs"] if v["mtp_depth"] == 5 and v["mtp_policy"] == "cost")
    assert run["sha256"] == r["direct"]["sha256"]
    groups[r["n"]] = [run]
for n, runs in groups.items():
    assert len(runs) == (2 if n <= 4096 else 1)
    assert all(r["input_tokens"] == n and r["mtp_depth"] == 5
               and r["mtp_policy"] == "cost" for r in runs)
decode = {n: stats(runs)["decode_tps"] for n, runs in groups.items()}
for n, key in [(3840, "short+repeat"), (520192, "long+extra"), (523776, "boundary")]:
    decode[n] = rows[key]["decode"]["cost5"]["decode_tps"]
assert decode.keys() == rates.keys()

violet = "#c2aaff"
text(60, 862, "Декод, токенов/с", 36, fg, True)
text(1540, 862, "Адаптивный MTP до 5  /  полный кэш префикса", 26, muted, False, "rm")
for v in range(100, 171, 10):
    y = 1288 - (v - 100) * 5
    text(122, y, str(v), 23, muted, False, "rm")
    path([(143, y), (1542, y)], line, 2 if v == 100 else 1)
points = [(x, 1288 - (decode[n] - 100) * 5) for (x, _), n in zip(pts, sorted(rates))]
path(points, violet, 5)
for (x, y), n in zip(points, sorted(rates)):
    clr = teal if n == 3840 else orange if n == 520192 else violet
    dot(x, y, clr, 10)
    text(x, 1328, str(n) if n >= 100000 else fmt(n, 0), 18, clr if clr != violet else fg, True, "mm")
    label_y = y + 36 if n in (768, 1536, 3840, 16384, 131072, 520192) else y - 36
    if n == 523776:
        label_y = y - 59
    rect(x - 40, label_y - 17, x + 40, label_y + 17, bg, 5)
    text(x, label_y, fmt(decode[n]), 24, clr, True, "mm")
text(60, 1392, "До 4 096 по два запуска, далее по одному, кроме", 24, muted)
text(746, 1392, "3 840 × 16", 24, teal, True)
text(932, 1392, "520 192 × 6", 24, orange, True)
text(60, 1438, "При входе до 4 096 включительно (кроме 3 840) ответ ограничен 32 токенами. Остальные лимиты — 512–4 096.", 23, muted)
path([(60, 1472), (1540, 1472)], line, 1)
text(60, 1510, "Префил включает токенизацию, декод — рассуждения. Веса в памяти. Шаг по оси X переменный.", 23, muted)
text(1540, 1510, "18.12.2026", 23, muted, False, "rm")
im = im.resize((W, 1550), Image.Resampling.LANCZOS)
im.paste(header)
im.save(lab / "prefill.png", optimize=True)
