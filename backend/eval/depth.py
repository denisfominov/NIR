"""Сколько новостей проверять моделью: 20, 40, 60 или 100. Пишет `results/depth.json` и `results/depth.md`.

    uv run python -m backend.eval.depth                 # вопрос о контексте, до 40 минут, затем оценки судьи

Вопрос о контексте (`backend/match/context.py`) задается о первых 100 новостях M3 каждой компании на dev, время каждого
ответа записывается. Глубины сравниваются по первой десятке (nDCG@10 порядка «балл M3 × балл связи») и по всей ленте:
сколько важных новостей в ней остается. В разметке dev новостей с дальних мест почти нет, поэтому судья оценивает
случайную часть из них, и итог пересчитывается на все: отдельно по местам и по баллу связи. Для сравнения взяты режим с
цитатами, который был в сервисе раньше, и нынешняя лента, где к сотне M3 добавлены новости по смыслу и конкуренты.
Последняя таблица показывает, после скольких ответов страница может показать первые новости ленты сервиса, не дожидаясь
остальных (`arrange` в `backend/service/feed.py`).

Новые оценки лежат в `results/depth.json`, а не в разметке dev: по ней уже посчитаны остальные таблицы.
"""

import itertools
import json
import random

from backend.company import store
from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import judge, metrics, report
from backend.eval.service_check import SERVICE, ServiceRanker, candidates
from backend.eval.slice import load_set, week_label, weeks
from backend.llm.client import LLMUnavailable, make_client
from backend.match import context
from backend.match.context import ALIEN, NEUTRAL
from backend.match.links import SERVICE_DEPTH, LinkRanker
from backend.match.score import rank
from backend.news.store import connect
from backend.service import feed

SAVED = report.RESULTS / "depth.json"
DEPTHS = (20, 40, 60, 100)
BANDS = ((0, 20), (20, 40), (40, 60), (60, 100))
SAMPLE = {"связь прямая": 60, "связь слабая": 25, "посторонняя": 40}      # столько новостей оценивается на полосу мест
PLAIN, QUOTES = "M3, без проверки", "M4, прежний режим с цитатами"
CHECK = 0.65              # секунд на проверку одной новости: медиана 19 лент сервиса по 130 новостей подряд, 24.12
STUDY = 29                 # секунд на разбор влияния одной новости, медиана 88 разборов 24.12
CAPS, SHOWN = (3.0, feed.CAP), (1, 5, 10)      # граница, с которой место новости известно, и сколько новостей показать


def level(score: float) -> str:
    return "связь прямая" if score >= NEUTRAL else "связь слабая" if score >= ALIEN else "посторонняя"


def ask(data: dict, companies: dict, by_id: dict) -> None:
    """Баллы связи. Файл сохраняется после каждой компании."""
    client = make_client()
    for cid, first in data["first"].items():
        scores = data["scores"].setdefault(cid, {})
        for news in (by_id[news_id] for news_id in first if news_id not in scores):
            scores[news["id"]] = round(context.ask(client, companies[cid], news), 4)
        save(data)


def by_both(data: dict, cid: str, count: int) -> dict[str, float]:
    """{новость: балл M3, умноженный на балл связи} для первых `count` новостей без посторонних, от большего."""
    found = {i: data["base"][cid][i] * data["scores"][cid][i] for i in data["first"][cid][:count]
             if data["scores"][cid][i] >= ALIEN}
    return dict(sorted(found.items(), key=lambda pair: -pair[1]))


def settled(news: list[dict], near: list[dict], first: list[str], scores: dict, cap: float, size: int) -> tuple:
    """После скольких ответов модели на странице стоят `size` новостей и какая их доля та же, что после проверки всех.
    Аргументы те же, что у `feed.arrange`. Если в проверенной ленте новостей меньше, ждать надо всех ответов."""
    def shown(count: int) -> list[str]:
        ready = feed.arrange(news, near, first, {news_id: scores[news_id] for news_id in first[:count]}, cap=cap)
        return feed.visible([entry for entry in ready if entry["settled"]], size)
    count = next((count for count in range(1, len(first)) if len(shown(count)) == size), len(first))
    final = shown(len(first))
    return count, len(set(shown(count)) & set(final)) / max(len(final), 1)


def places(companies: dict, items: list, now) -> dict[str, list]:
    """{«граница, новостей»: [после скольких ответов и доля совпавших] по компаниям} для ленты сервиса. Все ответы уже
    в кэше: их получил `ServiceRanker`."""
    client, by_id, found = make_client(), {item["id"]: item for item in items}, {}
    for company in map(store.with_competitors, companies.values()):
        news, near, first = candidates(company, items, now)
        scores = {news_id: context.known(client, company, by_id[news_id]) for news_id in first}
        for cap, size in itertools.product(CAPS, SHOWN):
            found.setdefault(f"{cap:.0f}, {size}", []).append(settled(news, near, first, scores, cap, size))
    return found


def orders(data: dict, companies: dict, items: list, now) -> dict[str, dict[str, list[str]]]:
    """{вариант: {компания: первые десять новостей}}."""
    client, found = make_client(), {}
    for cid, company in companies.items():
        feeds = {PLAIN: data["first"][cid]}
        feeds |= {f"M3 и контекст, {depth}": list(by_both(data, cid, depth)) for depth in DEPTHS}
        feeds[QUOTES] = LinkRanker(client, depth=SERVICE_DEPTH, refined=True)(company, items, now)
        feeds[SERVICE] = ServiceRanker(client)(company, items, now)
        for name, ids in feeds.items():
            found.setdefault(name, {})[cid] = ids[:10]
    return found


def strata(data: dict, judged: dict) -> dict[tuple, list[tuple[str, str]]]:
    """Пары «компания – новость» без оценки по полосам мест и баллу связи."""
    found = {}
    for cid, first in data["first"].items():
        for band in BANDS:
            for news_id in first[band[0]:band[1]]:
                if news_id not in judged[cid]:
                    found.setdefault((band, level(data["scores"][cid][news_id])), []).append((cid, news_id))
    return found


def assess(data: dict, companies: dict, judged: dict, tops: dict) -> None:
    """Оценки судьи: сначала новостям первых десяток, потом случайной части остальных."""
    client, conn = make_client(model=get_settings().judge_model), connect()
    shown = {(cid, news_id) for feeds in tops.values() for cid, ids in feeds.items() for news_id in ids}
    chosen = [pair for (_, name), pairs in sorted(strata(data, judged).items())
              for pair in random.Random(0).sample(sorted(pairs), min(SAMPLE[name], len(pairs)))]
    data["sample"] = [list(pair) for pair in chosen]
    for cid, news_id in [*sorted(shown), *sorted(chosen)]:  # подряд по компаниям: сервер модели читает профиль один раз
        known = data["grades"].setdefault(cid, {})
        if news_id in known or news_id in judged[cid]:
            continue
        news = judge.load_news(conn, news_id)
        try:
            known[news_id], _ = judge.grade(client, companies[cid], news, week_label(report.SLICES / "dev.json",
                                                                                    news["published_at"]))
        except LLMUnavailable:
            continue
        save(data)


def total(data: dict, judged: dict, depth: int, least: int, levels=("связь прямая", "связь слабая")) -> tuple:
    """Сколько новостей с оценкой не ниже `least` среди первых `depth` и ошибка этой оценки: известные пары
    считаются как есть, остальные – по доле в случайной части своей группы."""
    sampled, count, spread = {tuple(pair) for pair in data["sample"]}, 0, 0.0
    for cid, first in data["first"].items():
        count += sum(judged[cid].get(i, -1) >= least for i in first[:depth] if level(data["scores"][cid][i]) in levels)
    for (band, name), pairs in strata(data, judged).items():
        if band[1] > depth or name not in levels:
            continue
        found = [data["grades"][cid][i] for cid, i in pairs if (cid, i) in sampled and i in data["grades"].get(cid, {})
                 and data["grades"][cid][i] is not None]
        if found:
            hits = sum(grade >= least for grade in found)
            count += hits / len(found) * len(pairs)
            share = (hits + 1) / (len(found) + 2)             # иначе у выборки без единой ошибки ошибка была бы нулевой
            spread += len(pairs) * (len(pairs) - len(found)) * share * (1 - share) / len(found)
    return count, spread ** 0.5


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def write(data: dict, judged: dict, tops: dict) -> str:
    grades = {cid: judged[cid] | {i: grade for i, grade in data["grades"].get(cid, {}).items() if grade is not None}
              for cid in judged}
    order = sorted(cid for cid, known in grades.items() if any(known.values()))
    scores = {name: [metrics.ndcg_at_k(feeds[cid], grades[cid], 10) for cid in order] for name, feeds in tops.items()}
    count = len(data["first"])
    shown = {name: [grades[cid].get(i) for cid, ids in feeds.items() for i in ids] for name, feeds in tops.items()}

    def versus(name, base):
        mean, low, high = metrics.paired_bootstrap_difference(scores[name], scores[base])
        return f"{mean:+.3f} ({low:+.3f}…{high:+.3f})"
    lines = ["# Сколько новостей проверять", "",
             f"Новости dev, компаний {count}, с оценками выше нуля {len(order)}. Новых оценок судьи "
             f"{sum(map(len, data['grades'].values()))}, они лежат отдельно от разметки dev, поэтому nDCG@10 здесь "
             "отличается от основной таблицы.", "",
             "| Первая десятка | nDCG@10 | разность с M3 (95% интервал) | разность с прежним M4 | важных | "
             "не о компании |", "|---" * 6 + "|"]
    lines += [f"| {name} | {sum(values) / len(order):.3f} | {'–' if name == PLAIN else versus(name, PLAIN)} | "
              f"{'–' if name == QUOTES else versus(name, QUOTES)} | "
              f"{sum((grade or 0) >= metrics.RELEVANT_FROM for grade in shown[name])} | "
              f"{shown[name].count(0) / len(shown[name]):.0%} |" for name, values in scores.items()]
    lines += ["", f"На ответ уходит около {CHECK} с, когда новости одной компании проверяются подряд.", "",
              "Вся лента, на компанию в среднем. «Связанные» – с оценкой судьи 1–3, «важные» – 2–3.", "",
              "| Проверено новостей | время проверки, с | осталось в ленте | из них связанных | из них важных |",
              "|---|---|---|---|---|"]
    for depth in DEPTHS:
        passed = sum(data["scores"][cid][i] >= ALIEN for cid, first in data["first"].items() for i in first[:depth])
        found = [total(data, judged, depth, least) for least in (1, 2)]
        lines.append(f"| {depth} | {CHECK * depth:.0f} | {passed / count:.1f} | "
                     + " | ".join(f"{n / count:.1f} ± {1.96 * error / count:.1f}" for n, error in found) + " |")
    lost = [total(data, judged, 100, least, ("посторонняя",)) for least in (1, 2)]
    lines += ["", f"Среди убранных из первых 100 новостей на компанию приходится связанных {lost[0][0] / count:.1f} ± "
              f"{1.96 * lost[0][1] / count:.1f}, важных {lost[1][0] / count:.1f} ± {1.96 * lost[1][1] / count:.1f}. "
              f"Разбор влияния одной новости занимает около {STUDY} с, поэтому 20 новостей – "
              f"{20 * STUDY / 60:.0f} мин, 100 – {100 * STUDY / 60:.0f} мин.", "",
              "Когда страница может показать первые новости ленты сервиса. Место новости считается известным, если ее "
              "балл не меньше балла любой непроверенной, умноженного на границу. Похожие и свернутые новости не "
              "считаются.", "",
              "| Граница, новостей | ответов модели, медиана | у трех четвертей компаний не больше | совпадает с "
              "проверкой всех |", "|---|---|---|---|"]
    for name, found in data.get("places", {}).items():
        counts, same = sorted(answers for answers, _ in found), [share for _, share in found]
        lines.append(f"| {name} | {counts[len(counts) // 2]} | {counts[3 * len(counts) // 4]} | "
                     f"{sum(same) / len(same):.0%} |")
    lines.append("")
    text = "\n".join(lines)
    (report.RESULTS / "depth.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    items, start, end = load_set(report.SLICES / "dev.json")
    (_, now), = weeks(start, end)
    companies, by_id = load_profiles(), {item["id"]: item for item in items}
    data = {"first": {}, "scores": {}, "grades": {}, "sample": []}
    if SAVED.exists():
        data |= json.loads(SAVED.read_text(encoding="utf-8"))
    if data.get("prompt") != context.PROMPT_VERSION:     # вопрос изменился: баллы связи нужны новые, оценки остаются
        data |= {"prompt": context.PROMPT_VERSION, "scores": {}}
    data["base"] = {cid: {match.news_id: match.score for match in rank(company, items, now, k=100)}
                    for cid, company in companies.items()}
    data["first"] = {cid: list(scores) for cid, scores in data["base"].items()}
    ask(data, companies, by_id)
    judged = {cid: known for (cid, _), known in report.read_labeled("dev")[1].items()}
    tops = orders(data, companies, items, now)
    data["places"] = places(companies, items, now)
    assess(data, companies, judged, tops)
    save(data)
    print(write(data, judged, tops))


if __name__ == "__main__":
    main()
