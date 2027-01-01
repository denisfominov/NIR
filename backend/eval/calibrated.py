"""Судья, откалиброванный по оценкам человека, и сравнение лент по нему. Пишет `results/judge.md`.

    uv run python -m backend.eval.calibrated                # таблицы по сохраненным баллам, модель не нужна
    uv run python -m backend.eval.calibrated ask test       # спросить судью о недостающих парах

Основной судья (`judge_v3`) строже человека в несколько раз. Здесь вопрос переписан (`judge_v4`), модель отвечает одной
цифрой, а балл – среднее по вероятностям цифр 0–3. Границы ступеней подобраны на 12 компаниях, на других 12 судья
проверен один раз. Условия и порядок проверки записаны в журнале `data/labels/README.md` 27.12.2026 до расчета. Таблицы
отчета остаются по основному судье, этот показывает, не держатся ли выводы на его строгости.
"""

import csv
import json
import sys
from contextlib import closing

import numpy as np

from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import fit, judge, labels, metrics, order, others, report, service_check
from backend.llm.client import make_client
from backend.match.context import value
from backend.news.store import connect

SAVED = report.RESULTS / "judge.json"
PROMPT = judge.PROMPT.with_name("judge_v4.md")
LIMITS = (1.0, 1.77, 1.91)                                 # с каких баллов ставятся 1, 2 и 3
WEEKS = {"test": "18.12–21.12", "service": "22.12–23.12"}
TITLES = {"test": "test, 18–21.12", "service": "сервис, 22–23.12", "others": "случайные отложенные, 24–26.12"}
JUDGES = {"old": "основной, `judge_v3`", "new": "откалиброванный, `judge_v4`"}


def step(score: float) -> int:
    return int(np.digitize(score, LIMITS))


def score(client, company, news: dict, week: str) -> float:
    """Балл судьи от 0 до 3: среднее по вероятностям цифр."""
    said = judge.messages(company, news, week)
    said[0]["content"] = PROMPT.read_text(encoding="utf-8").rstrip()
    return round(value(client.choose(said, "0123")), 3)


def by_human(saved: dict) -> list[dict]:
    """Пары, которые оценили человек и оба судьи."""
    held = {row["company"]: row["held"] for row in fit.read()}
    rows = [(name, *pair) for name in ("dev", "test") for pair in labels.judge_and_human(report.LABELS / name)]
    rows += [("fit", row["company"], row["news_id"], saved["old"].get(f"fit/{row['company']}/{row['news_id']}"),
              row["grade"]) for row in fit.read()]
    return [{"company": cid, "held": held[cid], "old": old, "human": human, "new": step(score)}
            for name, cid, news_id, old, human in rows
            if old is not None and (score := saved["human"].get(f"{name}/{cid}/{news_id}")) is not None]


def later(saved: dict) -> list[dict]:
    """Пары, которые человек оценил уже после калибровки, `data/labels/order.csv`."""
    held = {row["company"]: row["held"] for row in fit.read()}
    with order.LABELS.open(encoding="utf-8", newline="") as file:
        rows = [(f"order/{row['company']}/{row['news_id']}", row) for row in csv.DictReader(file)]
    return [{"company": row["company"], "held": held[row["company"]], "old": saved["old"][key],
             "human": int(row["grade"]), "new": step(saved["human"][key])}
            for key, row in rows if saved["old"].get(key) is not None and key in saved["human"]]


def closer(rows: list[dict], draws: int = 3000) -> tuple[float, float, float]:
    """На сколько каппа с человеком у откалиброванного судьи выше, и 95% интервал, бутстреп по компаниям."""
    def gap(found: list[dict]) -> float:
        human = [row["human"] for row in found]
        new, old = (labels.cohen_kappa([row[name] for row in found], human) for name in ("new", "old"))
        return new - old
    groups = [[row for row in rows if row["company"] == cid] for cid in sorted({row["company"] for row in rows})]
    rng = np.random.default_rng(0)
    spread = [gap([row for i in rng.integers(len(groups), size=len(groups)) for row in groups[i]])
              for _ in range(draws)]
    return gap(rows), *np.percentile(spread, [2.5, 97.5])


def agreement(rows: list[dict]) -> list[str]:
    lines = ["| Компании, пар | Судья | Каппа с человеком | Найдено важных | Лишних | Найдено не о компании | Лишних |",
             "|---" * 7 + "|"]
    for held, title in (((False,), "настройка"), ((True,), "проверка"), ((False, True), "все")):
        found = [row for row in rows if row["held"] in held]
        for name, label in JUDGES.items():
            kappa = labels.cohen_kappa([row[name] for row in found], [row["human"] for row in found])
            hits, extra = (sum(row[name] >= metrics.RELEVANT_FROM and (row["human"] >= metrics.RELEVANT_FROM) == right
                               for row in found) for right in (True, False))
            important = sum(row["human"] >= metrics.RELEVANT_FROM for row in found)
            alien, wrong = (sum(row[name] == 0 and (row["human"] == 0) == right for row in found)
                            for right in (True, False))
            lines.append(f"| {title}, {len(found)} | {label} | {kappa:.2f} | {hits} из {important} | {extra} | "
                         f"{alien} из {sum(row['human'] == 0 for row in found)} | {wrong} |")
    return lines


def feeds() -> dict[str, tuple[dict, list[tuple[str, str]]]]:
    """Сохраненные ленты и какие из них сравниваются."""
    test = {cid: feed for (cid, _), feed in report.read_runs("test")["methods"].items()}
    random = json.loads(others.SAVED.read_text(encoding="utf-8"))
    return {"test": (test, [(report.LLM_METHOD, service_check.WORDS), (report.LLM_METHOD, report.REFERENCE)]),
            "service": (json.loads(service_check.SAVED.read_text(encoding="utf-8"))["tops"],
                        [(service_check.SERVICE, service_check.WORDS), (service_check.CHECKED, service_check.PLAIN)]),
            "others": ({one["name"]: random["feeds"][one["name"]] for one in random["companies"]
                        if one["part"] == "held"}, [("model", "BM25"), ("model", "words")])}


def graded(scores: dict[str, float], tops: dict) -> dict[str, dict[str, int]]:
    grades = {cid: {} for cid in tops}
    for key, score in scores.items():
        cid, news_id = key.rsplit("/", 1)
        if cid in grades:
            grades[cid][news_id] = step(score)
    return grades


def compared(saved: dict) -> list[str]:
    if not set(TITLES) & set(saved):
        return []
    held = {row["company"] for row in fit.read() if row["held"]}
    lines = ["| Новости | Компаний | Ленты | nDCG@10 | Разность (95% интервал) | p | Важных новостей | Не о компании |",
             "|---" * 8 + "|"]
    for part, (tops, versus) in feeds().items():
        if part not in saved:
            continue
        grades = graded(saved[part], tops)
        for one, other in versus:
            for names in [list(tops)] + ([sorted(held & set(tops))] if held & set(tops) else []):
                ours, theirs = ([metrics.ndcg_at_k(tops[cid][name], grades[cid], 10) for cid in names]
                                for name in (one, other))
                shown = [[grades[cid].get(news_id, 0) for cid in names for news_id in tops[cid][name][:10]]
                         for name in (one, other)]
                good = [sum(grade >= metrics.RELEVANT_FROM for grade in found) for found in shown]
                alien = [f"{found.count(0) / len(found):.0%}" for found in shown]
                diff, low, high = metrics.paired_bootstrap_difference(ours, theirs)
                p = metrics.paired_permutation_test(ours, theirs)
                titles = " и ".join(others.FEEDS.get(name, name) for name in (one, other))
                lines.append(f"| {TITLES[part]} | {len(names)} | {titles} | {np.mean(ours):.3f} и "
                             f"{np.mean(theirs):.3f} | {diff:+.3f} ({low:+.3f}…{high:+.3f}) | {p:.4f} | "
                             f"{good[0]} и {good[1]} | {alien[0]} и {alien[1]} |")
    return lines


def parts(saved: dict) -> list[str]:
    """M3 на test без одной из частей: те же ленты, что в `results/test.md`, оценки этого судьи."""
    if "test" not in saved:
        return []
    runs = report.read_runs("test")
    tops = {cid: {report.REFERENCE: found[report.REFERENCE], **runs["ablation"][cid, week]}
            for (cid, week), found in runs["methods"].items()}
    grades = graded(saved["test"], tops)
    scores = {name: [metrics.ndcg_at_k(tops[cid][name], grades[cid], 10) for cid in tops]
              for name in tops[min(tops)] if name.startswith("M3")}
    base = scores.pop(report.REFERENCE)
    p = metrics.holm({name: metrics.paired_permutation_test(found, base) for name, found in scores.items()})
    lines = [f"Среднее {report.REFERENCE} {np.mean(base):.3f}, p с поправкой Холма.", "",
             "| Вариант | nDCG@10 | Разность с M3 (95% интервал) | p |", "|---" * 4 + "|"]
    for name, found in sorted(scores.items(), key=lambda one: np.mean(one[1])):
        diff, low, high = metrics.paired_bootstrap_difference(found, base)
        lines.append(f"| {name} | {np.mean(found):.3f} | {diff:+.3f} ({low:+.3f}…{high:+.3f}) | {p[name]:.3f} |")
    return lines


def wanted(part: str) -> list[str]:
    """Какие пары оцениваются: на test те же, что у основного судьи, на остальных – все новости сохраненных лент."""
    if part == "test":
        return [f"{cid}/{news_id}" for (cid, _), found in report.read_labeled("test")[1].items() for news_id in found]
    return [f"{cid}/{news_id}" for cid, tops in feeds()[part][0].items()
            for news_id in dict.fromkeys(one for top in tops.values() for one in top)]


def ask(part: str) -> None:
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    client, profiles = make_client(model=get_settings().judge_model), load_profiles()
    with closing(connect()) as conn:
        for key in wanted(part):
            cid, news_id = key.split("/")
            if key in saved.setdefault(part, {}) or (news := judge.load_news(conn, news_id)) is None:
                continue
            saved[part][key] = score(client, profiles[cid], news, WEEKS[part])
            SAVED.write_text(json.dumps(saved, ensure_ascii=False) + "\n", encoding="utf-8")


def write() -> str:
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    known = []
    for rows in (by_human(saved), later(saved)):
        diff, low, high = closer([row for row in rows if row["held"]])
        known.append([*agreement(rows), "",
                      f"На проверке каппа выше на {diff:.2f}, 95% интервал {low:.2f}…{high:.2f}."])
    text = "\n".join(["# Судья, откалиброванный по оценкам человека", "",
                      f"Границы ступеней подобраны на 12 компаниях: {', '.join(map(str, LIMITS))}.", "",
                      *known[0], "", "## Новые оценки человека, 24–25.12, после калибровки", "", *known[1],
                      *(["", "## Те же ленты, новые оценки", "", *found] if (found := compared(saved)) else []),
                      *(["", "## Что дает каждая часть M3, test", "", *found] if (found := parts(saved)) else []), ""])
    SAVED.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    ask(sys.argv[2]) if sys.argv[1:2] == ["ask"] else print(write())
