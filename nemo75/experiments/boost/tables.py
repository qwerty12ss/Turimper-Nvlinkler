"""Generate a compact Russian performance report from checked token sequences."""

from pathlib import Path
import json

lab = Path(__file__).parent


def read(name):
    return json.loads((lab / (name + ".json")).read_text())


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def frac(a, b):
    return f(100 * a / b, 1) if b else "—"


def tests():
    groups = read("checked")
    lines = [
        "# Проверка сборки Nano через локальный сокет",
        "",
        "Холодный префил измерен от начала обработки запроса сервером до первого ID, включая токенизацию. Перед каждым новым заданием префикс сбрасывается. Веса уже загружены. Декод посчитан по суммарному времени после первого ID. Скорость включает внутренние токены модели. Время внешнего клиента сюда не входит.",
        "",
        "Для каждого задания сначала выполнен жадный проход основной модели без черновика. Для последующих вызовов того же задания подтверждено повторное использование всех входных ID. Хеш SHA-256 и длина полного ответа, включая служебные ID и рассуждение, должны точно совпасть с жадным проходом. В сравнение с предыдущей сборкой включены только одинаковые хеши текста запроса и лимиты генерации. Результаты относятся к этому набору входов.",
        "",
        "Число после названия политики задаёт верхний предел кандидатов. В каждом окне есть также одна обязательная позиция основной модели. Принятие считается по числу принятых ID среди предложенных. Кэш экспертов учитывает попадания по обращениям к весам. Время до первого токена измерено отдельно от скорости декода.",
        "",
        "| Входные ID | Контроли | Сверки | Сверенные ID | Холодный префил, т/с | Декод cost 5, т/с | Диапазон, т/с | Медиана до первого ID при повторе, мс |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    blocks = []
    for name, row in groups.items():
        cases = [c for tag in row["tags"] for c in read("service_" + tag)]
        sizes = sorted({c["n"] for c in cases})
        size = str(sizes[0]) if len(sizes) == 1 else f"{sizes[0]}–{sizes[-1]}"
        if name == "extra":
            size += " (дополнительные задания)"
        if name == "long+extra":
            size += " (все шесть заданий)"
        d = row["decode"]["cost5"]
        lines.append(
            f"| {size} | {row['controls']} | {row['comparisons']} | {row['verified_ids']} | {f(row['cold_tps'], 1)} | {f(d['decode_tps'])} | {f(d['minimum'], 1)}–{f(d['maximum'], 1)} | {f(d['ttft_median'])} |"
        )
        links = ", ".join(f"[{tag}](service_{tag}.json)" for tag in row["tags"])
        blocks += [
            "",
            f"## Входные ID · {size}",
            "",
            f"Первичные данные в {links}. С предыдущей сборкой дополнительно сверено ответов — {row['also_checked_vs_previous']}. В серии cost 5 получено {d['total']} ID, из них {d['visible']} видимых. Часть запросов ограничена бюджетом и может завершиться до появления видимого ответа.",
            "",
            "| Режим | Токенов/с | Ранее | Принято, % | Окно, мс | ID за окно | Попадания в кэш экспертов, % |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, r in row["decode"].items():
            old = f(r["old_tps"]) if "old_tps" in r else "—"
            blocks.append(
                f"| {key[:-1]} {key[-1]} | {f(r['decode_tps'])} | {old} | {f(r['acceptance_pct'])} | {f(r['window_ms'])} | {f(r['tokens_per_window'], 3)} | {f(r['expert_hit_pct'])} |"
            )
        blocks += [
            "",
            "| Позиция j | Окон ровно с j кандидатами | Проверено на позиции j | Принято на позиции j | Доля, % |",
            "|---:|---:|---:|---:|---:|",
        ]
        for i, (p, a) in enumerate(
            zip(d["verified_by_position"], d["matched_by_position"]), 1
        ):
            blocks.append(f"| {i} | {d['widths'][str(i)]} | {p} | {a} | {frac(a, p)} |")
        w, p, a = d["lookup"]
        blocks += [
            "",
            f"Для cost 5 в {w} окнах использовано продолжение из того же ответа. Из {p} таких кандидатов принято {a}.",
        ]
        if len(sizes) == 1 and (sizes[0] <= 4096 or sizes[0] >= 500000):
            goal = 150 if sizes[0] <= 4096 else 130
            blocks += [
                "",
                f"Ориентир {goal} токенов/с достигнут в {d['meets']} из {d['calls']} запросов. При неизменном выходе на окно для этой скорости требуется окно {f(d['required_window_ms'])} мс. Если сохранить время окна и число предложений, требуется принятие {f(d['needed_acceptance_pct'], 1)}%. Это независимые расчётные сценарии без учёта одиночного завершающего шага.",
            ]
        if name in {"mid", "long+extra", "tiny"}:
            blocks += [
                "",
                "| Задание | Вход | Выход | Видимые ID | Холодный префил, т/с | Декод cost 5, т/с | Окно, мс | Принято, % |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for c in cases:
                x = next(r for r in c["runs"] if r["mtp_depth"] == 5)
                blocks.append(
                    f"| {c['id']} | {c['n']} | {x['output_tokens']} | {x['visible_tokens']} | {f(c['n'] * 1000 / c['direct']['ttft_ms'], 1)} | {f(x['decode_tps'])} | {f(x['mtp_window_ms'])} | {f(x['mtp_acceptance_pct'])} |"
                )
    if "long+extra" in groups:
        lines += [
            "",
            "Строка для шести заданий объединяет первые три длинных задания и три дополнительных. Это повторная агрегация тех же запросов. При подсчёте числа сверок она не учитывается повторно.",
        ]
    lines += blocks
    if (lab / "service_warm.json").is_file():
        lines += [
            "",
            "## Редактирование длинного префикса",
            "",
            "Сравнение [исходного эксперимента](edits_long.json) и [сервера](service_warm.json). После каждой правки проверены все глубины и жадный контроль. Каждый вызов ограничен 96 выходными токенами. Время до первого токена относится к первому вызову после изменения.",
            "",
            "| Вход | Раньше из кэша | Теперь из кэша | Раньше, мс | Теперь, мс |",
            "|---:|---:|---:|---:|---:|",
        ]
        for before, after in zip(read("edits_long"), read("service_warm"), strict=True):
            r = before["measured"]
            z = after["runs"][0]
            assert {a["mtp_depth"] for a in after["runs"]} == set(range(6))
            assert all(a["sha256"] == r["sha256"] for a in after["runs"])
            lines.append(
                f"| {z['input_tokens']} | {r['cached']} | {z['cached']} | {f(r['ttft_ms'])} | {f(z['ttft_ms'])} |"
            )
    if (lab / "lengths_summary.json").is_file():
        lines += [
            "",
            "## Короткие входы",
            "",
            "[Два задания](lengths.json) с разным порядком длин. Каждая длина измерена без префикса, затем с полным повтором и сверкой 32 выходных ID. В отличие от первой серии на 512 токенах, перед замером нет перехода с контекста в полмиллиона.",
            "",
            "| Вход | Холодный префил, т/с | До первого ID, мс | Повтор, мс |",
            "|---:|---:|---:|---:|",
        ]
        for r in read("lengths_summary"):
            fmt = lambda field: " / ".join(f(x) for x in r[field])
            lines.append(
                f"| {r['n']} | {f(r['cold_tps'], 1)} | {fmt('cold_ms')} | {fmt('warm_ms')} |"
            )
    if (lab / "stages.json").is_file():
        lines += [
            "",
            "## Профиль декода",
            "",
            "[Отдельный прогон](stages.json) с инструментированием. Время черновика включает выбор глубины и поиск повторов. Верификация включает получение ID. Остаток включает накладные расходы профилировщика. Эти данные исключены из таблиц скорости.",
            "",
            "| Вход | Предел | Черновик, мс | Верификация, мс | Фиксация, мс | Остаток, мс | Окно, мс |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in read("stages"):
            fields = " | ".join(
                f(r[k], 3)
                for k in ("draft_ms", "verify_ms", "commit_ms", "other_ms", "window_ms")
            )
            lines.append(f"| {r['n']} | {r['cap']} | {fields} |")
    lines += [
        "",
        "Сводка и обратная проверка в [checked.json](checked.json). Методика, аппаратные счётчики и ограничения описаны в [журнале](README.md).",
    ]
    (lab / "SERVICE.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    tests()
