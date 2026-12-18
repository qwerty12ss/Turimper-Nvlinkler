"""Generate the live-run tables from the individual client response summaries."""

from pathlib import Path
import json
from statistics import median
from summary_live import summarize

directory = Path(__file__).parent


def read(name):
    return json.loads((directory / (name + ".json")).read_text())


def f(n, digits=1):
    return f"{n:.{digits}f}".replace(".", ",")


def tables(rows):
    by_length = {}
    for r in rows:
        by_length.setdefault(r["length"], []).append(r)
    yield "| Вход | Пар | Префил | Мин. | ≥2000 | Декод | Мин. | ≥100 | Повтор до 1-го ID, мс | Декод повтора | Мин. | ≥100 |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for n, g in sorted(by_length.items()):
        assert len({r["id"] for r in g}) == len(g)
        c, w = summarize(g)
        assert c["mode"] == "cold" and w["mode"] == "warm" and c["count"] == w["count"]
        yield f"|{n}|{len(g)}|{f(c['prefill_weighted'])}|{f(c['prefill_min'])}|{c['prefill_goal']}|{f(c['decode_weighted'])}|{f(c['decode_min'])}|{c['decode_goal']}|{f(w['ttft_median_ms'], 2)}|{f(w['decode_weighted'])}|{f(w['decode_min'])}|{w['decode_goal']}|"
    yield ""
    yield "| Вход | Лимит | EOS | Есть видимый текст | Есть ключ | Токенов всего¹ | Видимых¹ | Медиана времени, с | Медиана повтора, с | Видимых/с | На повторе |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for n, g in sorted(by_length.items()):
        c, w = summarize(g)
        output = sum(r["cold"]["output_tokens"] for r in g)
        vis = sum(r["cold"]["visible_tokens"] for r in g)
        ct, wt = (
            median(r[mode]["wall_ms"] for r in g) / 1000 for mode in ("cold", "warm")
        )
        budget = 4096 if "keyword" in c else 512
        key = c.get("keyword", "—")
        yield f"|{n}|{budget}|{c['eos']}|{c['visible']}|{key}|{output}|{vis}|{f(ct, 2)}|{f(wt, 2)}|{f(c['visible_per_wall_second'], 2)}|{f(w['visible_per_wall_second'], 2)}|"
    yield ""
    yield "¹ Сумма по первому вызову каждого задания. На повторах выходные последовательности полностью совпали."
    yield ""
    yield "| Вход | Ёмкость KV | Среднее число экспертов в слое на декоде | Минимум свободно на GPU 3, МиБ | На GPU 4, МиБ |"
    yield "|---:|---:|---:|---:|---:|"
    for n, g in sorted(by_length.items()):
        st = [r["status"] for r in g]
        cap = sorted({value for s in st for value in s["kv_capacity"].values()})
        slots = sorted({s["mean_expert_slots"] for s in st})
        free = [min(s["free_MiB"][i] for s in st) for i in [0, 1]]
        yield f"|{n}|{', '.join(map(str, cap))}|{', '.join(map(str, slots))}|{free[0]}|{free[1]}|"
    yield ""

    yield "| Вход | Окон верификации | Предложено | Принято | Доля | Выходных ID на окно | мс на окно |"
    yield "|---:|---:|---:|---:|---:|---:|---:|"
    for n, g in sorted(by_length.items()):

        def total(k):
            return sum(r["cold"][k] for r in g)

        a, b, c = total("windows"), total("proposals"), total("accepted")
        assert all(
            0
            <= r["cold"]["output_tokens"]
            - 1
            - r["cold"]["accepted"]
            - r["cold"]["windows"]
            <= 1
            for r in g
        )
        yield f"|{n}|{a}|{b}|{c}|{f(c / b * 100)}%|{f(1 + c / a, 3)}|{f(total('decode_ms') / a, 2)}|"
    yield ""
    yield "Для первого вызова каждой пары приведены фактические счётчики MTP. Каждое окно даёт одно предсказание основной модели и до двух подтверждённых предложений. Среднее время окна включает весь декод, включая возможный последний одиночный шаг."
    yield ""


def report():
    yield "# Проверка Turimper Nano через CLI · 18 декабря 2026"
    yield ""
    yield "Две RTX 2080 Ti 22 ГиБ с NV2. Сервер работает непрерывно. Префикс перед первым вызовом каждой пары сбрасывается через `--refresh`. Размещение экспертов и выделенная память могут зависеть от предыдущих запросов. Повтор с `--reuse` заново генерирует тот же ответ. Сравнивается SHA-256 всех выходных ID, включая служебные."
    yield ""
    yield "Префил в токенах/с рассчитан от получения текста движком до первого ID. Декод в токенах/с включает рассуждение и верификацию, первый ID исключён. Приведены суммарные скорости, минимумы по запросам и число запросов, достигших порога. Задержка до первого ID повтора — медиана внутри сервиса. Вторая таблица каждой серии показывает время всей команды, включая передачу текста и получение ответа. CLI возвращает готовый ответ целиком. Видимая скорость равна суммарному числу видимых ID, делённому на суммарное время команд."
    yield ""
    yield "Свободная память указана по статусу после каждой пары. Пиковое потребление внутри префила может быть выше."
    yield ""
    for tag, title, description in (
        (
            "cli_full",
            "Документы с вопросом",
            "Ключевая деталь помещена в разных местах документа. Часть корпуса повторяется. Наличие строки в ответе — базовая проверка извлечения сведений. Она не устанавливает правильность рассуждения, программы или запроса SQL. Выход ограничен 4096 ID, сумма ввода и бюджета не превышает 262144.",
        ),
        (
            "cli_matrix",
            "Короткие задания",
            "Фиксированный бюджет 512 ID служит для сравнения с предыдущей сборкой. На сложных заданиях он может закончиться во время рассуждения. На совпавших текстах каждый результат сверяется с отдельной серией с фиксированным начальным размещением экспертов.",
        ),
    ):
        if not (directory / (tag + ".json")).exists():
            continue
        rows = read(tag)
        yield "## " + title
        yield ""
        yield description
        yield ""
        yield from tables(rows)
        validated = sum(
            r["cold"].get("matrix_checked", False)
            or r["cold"].get("direct_checked", False)
            for r in rows
        )
        yield f"[Исходные измерения](experiments/profile/{tag}.json) покрывают {len(rows)} заданий с повторами. Дополнительная сверка с предыдущей серией при одинаковом входе и сопоставимой длине вывода прошла для {validated} из {len(rows)} заданий."
        yield ""
    yield "[Методика и контрольные опыты](experiments/RESEARCH.md) · [Запуск](README.md) · [Сценарий проверки](experiments/profile/accept.sh)"
    yield ""


if __name__ == "__main__":
    print("\n".join(report()))
