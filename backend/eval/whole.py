"""Что дает проверка связи по всей новости, а не по первым 300 знакам. Пишет `results/whole.json` и `results/whole.md`.

    uv run python -m backend.eval.whole --ask         # ответы модели на dev, около двух часов
    uv run python -m backend.eval.whole --grade       # оценки судьи по полному тексту
    uv run python -m backend.eval.whole               # таблица

Лента строится как в сервисе. Меняется только текст, который модель видит в вопросе о связи с компанией. Первые десятки
всех вариантов судья оценивает по полному тексту: по началу статьи он не заметил бы того, что написано дальше. Условия
записаны в журнале разметки до первого ответа.
"""

import argparse
import json
import time
from contextlib import closing

from backend.company import store
from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import judge, metrics, report
from backend.eval.service_check import candidates
from backend.eval.slice import load_set, week_label, weeks
from backend.llm.client import LLMUnavailable, make_client
from backend.match import context
from backend.match.links import news_parts
from backend.news.store import connect
from backend.service import feed

SAVED = report.RESULTS / "whole.json"
START, WHOLE, TOP = "первые 300 знаков", "вся новость", "300 знаков, у первых 40 вся новость"
FIRST = 40
JUDGED_CHARS = 9000                                       # для судьи серверу модели нужно окно 8192 токена


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def tops(found, near, first, short: dict, whole: dict) -> dict[str, list[str]]:
    """Первые десятки вариантов, порядок как в `service_check.ServiceRanker`."""
    def order(scores: dict) -> list[str]:
        ordered = feed.by_context(feed.checked(found, near, first, scores), scores)
        return [entry["id"] for entry in ordered
                if not entry["market"] and scores.get(entry["id"], context.NEUTRAL) >= context.ALIEN]
    reread = {news_id: whole[news_id] for news_id in order(short)[:FIRST] if news_id in whole}
    return {name: order(scores)[:10] for name, scores in
            {START: short, WHOLE: whole, TOP: short | reread}.items()}


def ask_whole(client, company, item) -> float:
    """Балл по всей новости. У длинной статьи берется часть, где связь с компанией сильнее."""
    return max(context.value(client.choose(context.messages(company, item, text=text), context.STEPS))
               for text in news_parts(item))


def ask(data: dict) -> None:
    """Ответы модели по всем новостям, которые проверяет сервис. Файл сохраняется после каждой компании."""
    items, start, end = load_set(report.SLICES / "dev.json")
    (_, now), = weeks(start, end)
    by_id, client = {item["id"]: item for item in items}, make_client()
    for cid, company in load_profiles().items():
        if cid in data["tops"]:
            continue
        company = store.with_competitors(company)
        found, near, first = candidates(company, items, now)
        news = [by_id[news_id] for news_id in first]
        short, began = context.read(client, company, news), time.monotonic()
        whole = context.read(client, company, news, ask=ask_whole)
        data["seconds"][cid] = round(time.monotonic() - began, 1)
        data["scores"][cid] = {name: {i: round(score, 4) for i, score in scores.items()}
                               for name, scores in ((START, short), (WHOLE, whole))}
        data["tops"][cid] = tops(found, near, first, short, whole)
        save(data)
        print(cid, len(first), data["seconds"][cid], flush=True)


def grade(data: dict) -> None:
    client, profiles = make_client(model=get_settings().judge_model), load_profiles()
    with closing(connect()) as conn:
        for cid, feeds in data["tops"].items():
            known = data["grades"].setdefault(cid, {})
            for news_id in sorted({i for ids in feeds.values() for i in ids} - set(known)):
                item = judge.load_news(conn, news_id)
                week = week_label(report.SLICES / "dev.json", item["published_at"])
                try:
                    known[news_id], _ = judge.grade(client, profiles[cid], item, week, JUDGED_CHARS)
                except LLMUnavailable:
                    continue
                save(data)
            print(cid, len(known), flush=True)


def write(data: dict) -> str:
    grades = {cid: {i: value for i, value in known.items() if value is not None}
              for cid, known in data["grades"].items()}
    order = sorted(cid for cid, known in grades.items() if any(known.values()))
    scores = {name: [metrics.ndcg_at_k(data["tops"][cid][name], grades[cid], 10) for cid in order]
              for name in (START, WHOLE, TOP)}
    fixed = metrics.holm({name: metrics.paired_permutation_test(scores[name], scores[START]) for name in (WHOLE, TOP)})
    lines = ["# Вся новость или ее начало", "",
             f"Лента сервиса на dev, компаний {len(order)}. Десятки оценил судья по полному тексту статей. Проверка "
             f"всех новостей целиком занимает {sum(data['seconds'].values()) / len(data['seconds']) / 60:.1f} мин на "
             "компанию.", "",
             "| Что читает модель | nDCG@10 | разность (95% интервал) | p с поправкой Холма | важных | не о компании |",
             "|---" * 6 + "|"]
    for name, values in scores.items():
        shown = [grades[cid].get(i) for cid in order for i in data["tops"][cid][name]]
        versus = "– | –"
        if name != START:
            mean, low, high = metrics.paired_bootstrap_difference(values, scores[START])
            versus = f"{mean:+.3f} ({low:+.3f}…{high:+.3f}) | {fixed[name]:.3f}"
        lines.append(f"| {name} | {sum(values) / len(values):.3f} | {versus} | "
                     f"{sum((one or 0) >= metrics.RELEVANT_FROM for one in shown)} | "
                     f"{shown.count(0) / len(shown):.0%} |")
    text = "\n".join([*lines, ""])
    (report.RESULTS / "whole.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", action="store_true")
    parser.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    data = {"tops": {}, "scores": {}, "seconds": {}, "grades": {}}
    if SAVED.exists():
        data |= json.loads(SAVED.read_text(encoding="utf-8"))
    if args.ask:
        ask(data)
    elif args.grade:
        grade(data)
    else:
        print(write(data))


if __name__ == "__main__":
    main()
