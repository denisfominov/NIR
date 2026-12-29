"""Можно ли ускорить проверку новостей меньшей моделью. Пишет `results/small.json` и `results/small.md`.

    uv run python -m backend.eval.small --model qwen2.5:7b-instruct      # около 15 минут, затем оценки судьи

Тот же вопрос о связи с компанией (`backend/match/context.py`) задается меньшей модели о первых 100 новостях M3 каждой
компании на dev. Проверяются два способа: меньшая модель отвечает вместо основной или только убирает посторонние
новости, а остальные читает основная. Ответы основной модели и оценки берутся из `results/depth.json`.
"""

import argparse
import json
import statistics
import time

from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import depth, judge, metrics, report
from backend.eval.slice import load_set, week_label
from backend.llm.client import HttpClient, LLMUnavailable, make_client
from backend.match import context
from backend.match.context import ALIEN
from backend.news.store import connect

SAVED = report.RESULTS / "small.json"
BASE, SMALL, BOTH = "основная модель", "меньшая модель вместо нее", "меньшая убирает посторонние, дальше основная"


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def ask(data: dict, first: dict, companies: dict, by_id: dict) -> None:
    """Баллы связи меньшей модели и секунды на ответ, мимо кэша. Файл сохраняется после каждой компании."""
    client = HttpClient(get_settings().llm_base_url, data["model"])
    for cid, news in first.items():
        scores = data["scores"].setdefault(cid, {})
        for news_id in news:
            if news_id not in scores:
                started = time.perf_counter()
                scores[news_id] = round(context.ask(client, companies[cid], by_id[news_id]), 4)
                data["seconds"].append(round(time.perf_counter() - started, 3))
        save(data)


def orders(data: dict, known: dict) -> dict[str, dict[str, list[str]]]:
    """{способ: {компания: первые десять новостей}}. `known` – данные `depth.json`."""
    kept = {cid: {i: score if data["scores"][cid][i] >= ALIEN else 0.0 for i, score in scores.items()}
            for cid, scores in known["scores"].items()}
    return {name: {cid: list(depth.by_both(known | {"scores": scores}, cid, 100))[:10] for cid in known["first"]}
            for name, scores in ((BASE, known["scores"]), (SMALL, data["scores"]), (BOTH, kept))}


def assess(data: dict, tops: dict, grades: dict, companies: dict) -> None:
    """Оценки судьи новостям первых десяток, у которых их еще нет."""
    client, conn = make_client(model=get_settings().judge_model), connect()
    for cid, news_id in sorted({(cid, i) for feeds in tops.values() for cid, ids in feeds.items() for i in ids}):
        if news_id in grades[cid]:
            continue
        news = judge.load_news(conn, news_id)
        week = week_label(report.SLICES / "dev.json", news["published_at"])
        try:
            grades[cid][news_id], _ = judge.grade(client, companies[cid], news, week)
        except LLMUnavailable:                            # судья зациклился: пара остается без оценки
            continue
        data["grades"].setdefault(cid, {})[news_id] = grades[cid][news_id]
        save(data)


def write(data: dict, known: dict, tops: dict, grades: dict) -> str:
    order = sorted(cid for cid, own in grades.items() if any(own.values()))
    scores = {name: [metrics.ndcg_at_k(feeds[cid], grades[cid], 10) for cid in order] for name, feeds in tops.items()}
    pairs = [(cid, i) for cid, first in known["first"].items() for i in first]
    passed = [(cid, i) for cid, i in pairs if known["scores"][cid][i] >= ALIEN]
    dropped = [(cid, i) for cid, i in pairs if data["scores"][cid][i] < ALIEN]
    lost = [grades[cid].get(i) for cid, i in passed if data["scores"][cid][i] < ALIEN]
    second = statistics.median(data["seconds"])
    spent = {BASE: depth.CHECK * 100, SMALL: second * 100,
             BOTH: second * 100 + depth.CHECK * (len(pairs) - len(dropped)) / len(known["first"])}
    rows = []
    for name, values in scores.items():
        mean, low, high = metrics.paired_bootstrap_difference(values, scores[BASE])
        shown = [grades[cid].get(i) or 0 for cid, ids in tops[name].items() for i in ids]
        versus = "–" if name == BASE else f"{mean:+.3f} ({low:+.3f}…{high:+.3f})"
        rows.append(f"| {name} | {statistics.mean(values):.3f} | {versus} | "
                    f"{sum(grade >= metrics.RELEVANT_FROM for grade in shown)} | {shown.count(0) / len(shown):.0%} | "
                    f"{spent[name]:.0f} |")
    text = "\n".join([
        "# Меньшая модель в проверке новостей", "",
        f"Модель {data['model']}, новости dev, первые 100 новостей M3 у {len(known['first'])} компаний. На ответ "
        f"уходит {second:.2f} с, у основной модели {depth.CHECK} с.", "",
        "| Кто проверяет | nDCG@10 | разность с основной (95% интервал) | важных в десятках | не о компании "
        "| секунд на 100 новостей |", "|---" * 6 + "|", *rows, "",
        f"Основная модель посторонними сочла {len(pairs) - len(passed)} новостей из {len(pairs)}, меньшая – "
        f"{len(dropped)}. Из тех, что оставила основная, меньшая убрала бы {len(lost)}: с оценкой судьи 2–3 – "
        f"{sum((grade or 0) >= metrics.RELEVANT_FROM for grade in lost)}, 1 – {lost.count(1)}, 0 – {lost.count(0)}, "
        f"без оценки – {lost.count(None)}.", ""])
    (report.RESULTS / "small.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    data = {"model": parser.parse_args().model, "scores": {}, "seconds": [], "grades": {}}
    if SAVED.exists():
        data |= json.loads(SAVED.read_text(encoding="utf-8"))
    known = json.loads(depth.SAVED.read_text(encoding="utf-8"))
    companies = load_profiles()
    ask(data, known["first"], companies, {item["id"]: item for item in load_set(report.SLICES / "dev.json")[0]})
    grades = {cid: own | {i: grade for i, grade in (known["grades"].get(cid, {}) | data["grades"].get(cid, {})).items()
                          if grade is not None}
              for (cid, _), own in report.read_labeled("dev")[1].items()}
    tops = orders(data, known)
    assess(data, tops, grades, companies)
    print(write(data, known, tops, grades))


if __name__ == "__main__":
    main()
