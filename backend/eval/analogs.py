"""Лента сервиса против других способов отбора на новостях 22–23 декабря. Пишет `results/analogs.md`.

    uv run python -m backend.eval.analogs                                     # таблица по сохраненным лентам и оценкам
    NEWS_DB_PATH=news-fresh.db uv run python -m backend.eval.analogs build    # ленты, нужны база и модели
    NEWS_DB_PATH=news-fresh.db uv run python -m backend.eval.analogs grade    # оценки новых новостей обоими судьями

Способы, которыми пользуются существующие сервисы, воспроизведены на тех же новостях: оповещение по названию компании,
запрос из ключевых слов, поиск по словам (BM25), поиск по смыслу и выбор, который делает сама языковая модель. Ленты
сервиса и BM25 взяты из `results/service-check.json`. Условия записаны в `data/labels/README.md` до расчета: сервис
назван точнее способа, если разность nDCG@10 положительна и p < 0,05 с поправкой Холма у обоих судей.
"""

import json
import sys
import time
from bisect import bisect_left
from contextlib import closing

from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import baselines, calibrated, judge, metrics, report, service_check
from backend.llm.client import LLMUnavailable, make_client
from backend.match import dense
from backend.match.bm25 import by_bm25
from backend.news.store import connect
from backend.news.window import load_window

SAVED = report.RESULTS / "analogs.json"
START, END, OURS, WORDS = service_check.START, service_check.END, service_check.SERVICE, service_check.WORDS
SECTIONS = (3, 9, 33, 35, 39, 43, 47, 53, 56, 63, 66, 68, 75, 82)          # последний класс каждого раздела ОКВЭД


def build() -> None:
    client = make_client()
    ways = {"по названию": baselines.by_name, "запрос мониторинга": baselines.by_query,
            "M2 векторы": dense.DenseRanker(dense.make_embedder()), "прямой выбор LLM": baselines.DirectChoice(client)}
    ready = json.loads(service_check.SAVED.read_text(encoding="utf-8"))["tops"]
    data = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {"tops": {}, "old": {}, "new": {}}
    data.setdefault("named", {})
    with closing(connect()) as conn:
        every = load_window(conn, START, END)
    for cid, company in load_profiles().items():
        if cid in data["tops"] and cid in data["named"]:
            continue
        news = [item for item in every if item["id"] not in service_check.SEEN.get(cid, ())]
        if cid in data["tops"]:
            name_news(data, cid, company, news)
            continue
        if by_bm25(company, news, END, k=10) != ready[cid][WORDS]:
            print("BM25 не повторил сохраненную десятку:", cid)
        data["tops"][cid] = {OURS: ready[cid][OURS], WORDS: ready[cid][WORDS],
                             **{name: way(company, news, END, k=10) for name, way in ways.items()}}
        name_news(data, cid, company, news)
        print(cid, flush=True)


def name_news(data: dict, cid: str, company, news: list[dict]) -> None:
    """Запоминает, какие из показанных новостей называют компанию: остальные оповещение найти не может."""
    shown = {news_id for top in data["tops"][cid].values() for news_id in top}
    data["named"][cid] = baselines.by_name(company, [item for item in news if item["id"] in shown], END, len(shown))
    save(data)


def unnamed(data: dict, grades: dict[str, dict[str, int]]) -> set[tuple[str, str]]:
    """Важные новости, где компания не названа, среди всех, что показал хотя бы один способ."""
    return {(cid, news_id) for cid, found in grades.items() for news_id, one in found.items()
            if one >= metrics.RELEVANT_FROM and news_id not in data["named"][cid]}


def patient(ask, attempts: int = 4):
    """Ответ судьи. Пока сервер загружает другую модель, он отвечает ошибкой, поэтому вопрос повторяется. Если ответа
    так и нет, пара остается без оценки, и следующий запуск спросит о ней снова."""
    for attempt in range(attempts):
        try:
            return ask()
        except LLMUnavailable:
            time.sleep(10 * (attempt + 1))
    return None


def grade() -> None:
    """Новости, которые судьи уже оценили на этих днях, берутся готовыми."""
    data, profiles = json.loads(SAVED.read_text(encoding="utf-8")), load_profiles()
    old = json.loads(service_check.SAVED.read_text(encoding="utf-8"))["grades"]
    new = json.loads(calibrated.SAVED.read_text(encoding="utf-8"))["service"]
    client, week = make_client(model=get_settings().judge_model), calibrated.WEEKS["service"]
    with closing(connect()) as conn:
        for cid, tops in data["tops"].items():
            for news_id in dict.fromkeys(one for top in tops.values() for one in top):
                key, item = f"{cid}/{news_id}", judge.load_news(conn, news_id)
                judge.need(int(item is not None), 1, "22–23.12")
                if data["old"].get(key) is None:
                    known = old[cid].get(news_id)
                    data["old"][key] = known if known is not None else patient(
                        lambda cid=cid, item=item: judge.grade(client, profiles[cid], item, week)[0])
                if data["new"].get(key) is None:
                    data["new"][key] = new[key] if key in new else patient(
                        lambda cid=cid, item=item: calibrated.score(client, profiles[cid], item, week))
            save(data)
            print(cid, flush=True)


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def compared(data: dict) -> list[str]:
    tops, lines, okved = data["tops"], [], {cid: int(one.okved[:2]) for cid, one in load_profiles().items()}
    classes = [okved.get(cid, 99) for cid in tops]
    sections = [bisect_left(SECTIONS, one) for one in classes]
    graded = {"old": {cid: {} for cid in tops}, "new": calibrated.graded(data["new"], tops)}
    for key, one in data["old"].items():
        graded["old"][key.split("/")[0]][key.split("/")[1]] = one or 0
    for name, title in calibrated.JUDGES.items():
        grades = graded[name]
        scores = {way: [metrics.ndcg_at_k(tops[cid][way], grades[cid], 10) for cid in tops] for way in tops[min(tops)]}
        p, close, wide = ({way: metrics.paired_permutation_test(scores[OURS], found, groups=groups)
                           for way, found in scores.items() if way != OURS} for groups in (None, classes, sections))
        p, close = metrics.holm(p), metrics.holm(close)
        lines += ["", f"## Судья: {title}", "", "| Способ | nDCG@10 | Сервис точнее на (95% интервал) | p, Холм | "
                  f"p, {len(set(classes))} отраслей, Холм | Важных | Из них без названия компании | Не о компании |",
                  "|---" * 8 + "|"]
        hidden = unnamed(data, grades)
        for way, found in scores.items():
            shown = [grades[cid].get(news_id, 0) for cid in tops for news_id in tops[cid][way]]
            gap = "– | – | –"
            if way != OURS:
                diff, low, high = metrics.paired_bootstrap_difference(scores[OURS], found)
                gap = (f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | {report._p(p[way])} | "
                       f"{report._p(close[way])}")
            lines.append(f"| {way} | {sum(found) / len(found):.3f} | {gap} | "
                         f"{sum(grade >= metrics.RELEVANT_FROM for grade in shown)} из {len(shown)} | "
                         f"{sum((cid, one) in hidden for cid in tops for one in tops[cid][way])} из {len(hidden)} | "
                         f"{shown.count(0) / max(len(shown), 1):.0%} |")
        count = len(set(sections))
        lines += ["", f"По {count} разделам ОКВЭД p без поправки от {min(wide.values()):.3f} до "
                  f"{max(wide.values()):.3f}, а меньше {2 ** (1 - count):.3f} при таком числе групп оно быть не может."]
    return lines


def write() -> str:
    data = json.loads(SAVED.read_text(encoding="utf-8"))
    shown = {f"{cid}/{news_id}" for cid, tops in data["tops"].items() for top in tops.values() for news_id in top}
    empty = sum(data[name].get(key) is None for name in ("old", "new") for key in shown)
    if empty > service_check.FAILED:
        raise SystemExit(f"Нет оценок: {empty}. Сначала нужен шаг grade.")
    text = "\n".join(["# Лента сервиса и другие способы отбора, новости 22–23.12.2026", "",
                      f"Компаний {len(data['tops'])}, пар «компания – новость» {len(shown)}. Без ответа судьи {empty}: "
                      "сервер оборвал ответ, такая новость считается неважной. Отрасль – первые "
                      "две цифры ОКВЭД: компании одной отрасли получают одни и те же новости, поэтому p посчитано и "
                      "так, что отрасль целиком идет за одно наблюдение.", *compared(data), ""])
    SAVED.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    {"build": build, "grade": grade}[sys.argv[1]]() if sys.argv[1:] else print(write())
