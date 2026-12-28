"""Что дает профиль именно этой компании в ленте и в поиске по словам.

    NEWS_DB_PATH=news-eval.db uv run python -m backend.eval.personal --judge   # оценить новые пары, около часа
    uv run python -m backend.eval.personal                                     # только таблицы, без базы и моделей

Своя лента M3 сравнивается с одной лентой на всех и с лентой соседа по отрасли, веса у всех одни и те же, новости из
dev. «Общая» – десять новостей с наибольшей суммой баллов M3 по всем компаниям, «сосед» – лента другой компании той же
отрасли. Если соседей двое, результат усредняется. Важность новости всегда оценивается для той компании, которой лента
показана.

Поиск проверяется на двух запросах для каждой компании, это главные слова двух первых тем ее профиля. Все найденные
новости содержат слова запроса, поэтому сравнивается только порядок: как в сервисе, с множителем компании, и без него.

Пары, которых нет в разметке dev, оценивает тот же судья, их оценки лежат отдельно, в `results/personal.json`. Таблицы
пишутся в `results/personal.md`.
"""

import argparse
import json
from collections import Counter

from backend import factors
from backend.company.load import load_profiles
from backend.eval import metrics, report
from backend.eval.drafts import assess
from backend.eval.slice import load_set
from backend.match.score import Weights, freshness, rank
from backend.match.search import search
from backend.service import feed

SET = "dev"
SAVED = report.RESULTS / "personal.json"
OWN, NAMELESS = "по своему профилю", "по своему профилю без названия компании"
COMMON, NEIGHBOUR = "общая для всех компаний", "по профилю соседа по отрасли"
PLANNED = (COMMON, NEIGHBOUR)                          # эти сравнения записаны в журнал до оценок
WITH, WITHOUT = "с множителем компании, как в сервисе", "без множителя компании"
QUERIES = {"key_rate": "ключевая ставка", "fx": "курс рубля", "inflation": "инфляция", "foreign_trade": "пошлины",
           "sanctions": "санкции", "export": "экспорт", "labor_market": "кадры", "consumer_demand": "спрос",
           "real_estate": "недвижимость", "public_procurement": "бюджет", "logistics": "логистика",
           "energy_tariffs": "тарифы", "commodities:oil_gas": "цены на нефть", "commodities:metals": "металлы",
           "commodities:agri": "зерно", "commodities:gold": "золото", "it_regulation": "персональные данные",
           "tourism": "туризм", "healthcare_regulation": "лекарства", "taxes": "налоги", "regulation": "закон"}

Grades = dict[str, dict[str, int]]                     # оценка новости для компании
Feeds = dict[str, dict[str, list[list[str]]]]          # списки новостей ленты у компании, соседей бывает двое


def neighbours(profiles, digits: int | None = None) -> dict[str, list[str]]:
    """Другие компании той же отрасли словаря, а с `digits` – с теми же первыми цифрами кода ОКВЭД."""
    kind = {key: company.okved[:digits] if digits else factors.industry_of(company.okved)
            for key, company in profiles.items()}
    return {key: [other for other in sorted(kind) if other != key and kind[other] == kind[key]] for key in kind}


def common_feed(profiles, items, now, k: int = 10) -> list[str]:
    total: Counter = Counter()
    for company in profiles.values():
        for match in rank(company, items, now, k=len(items)):
            total[match.news_id] += match.score
    return sorted(total, key=lambda news_id: (-total[news_id], news_id))[:k]


def feeds(profiles, runs: dict, common: list[str]) -> Feeds:
    """Своя лента и лента без названия берутся из сохраненных прогонов, соседу принадлежит его собственная лента."""
    own = {feed[0]: lists[report.REFERENCE] for feed, lists in runs["methods"].items()}
    nameless = {feed[0]: lists["M3 без названия компании"] for feed, lists in runs["ablation"].items()}
    return {OWN: {key: [ids] for key, ids in own.items()}, NAMELESS: {key: [ids] for key, ids in nameless.items()},
            COMMON: {key: [common] for key in own},
            NEIGHBOUR: {key: [own[other] for other in others] for key, others in neighbours(profiles).items()}}


def searches(company, items, now, k: int = 10) -> dict[str, dict]:
    """Первые `k` найденных новостей по двум запросам: в порядке сервиса и по баллу BM25 со свежестью. `titled` –
    новости, у которых все слова запроса стоят в заголовке."""
    result = {}
    for query in [QUERIES[topic.key] for topic in company.topics[:2]]:
        found, half = search(items, query), Weights().half_life_hours
        plain = {item["id"]: (ball * freshness(item["published_at"], now, half), item["published_at"])
                 for item, ball, *_ in found}
        lists = {WITH: [entry["id"] for entry in feed.by_query(company, items, now, query)[:k]],
                 WITHOUT: sorted(plain, key=plain.get, reverse=True)[:k]}
        titles = [{**item, "summary": "", "body": ""} for item, *_ in found if item["id"] in sum(lists.values(), [])]
        result[query] = {"found": len(found), "titled": [item["id"] for item, *_ in search(titles, query)], **lists}
    return result


def known_of(found: Feeds, judged: Grades, new: Grades) -> tuple[Grades, int, int]:
    """Разметка dev и новые оценки только тех новостей, которые есть в этих списках: оценки, полученные для поиска, не
    меняют идеальную ленту в сравнении лент. Рядом – сколько новых оценок взято и скольких пар не хватает."""
    grades, taken, missing = {}, 0, 0
    for key, known in judged.items():
        shown = {news_id for by_company in found.values() for ids in by_company.get(key, []) for news_id in ids}
        added = {news_id: grade for news_id, grade in new.get(key, {}).items() if news_id in shown}
        grades[key], taken = known | added, taken + len(added)
        missing += len(shown - {*grades[key]})
    return grades, taken, missing


def measure(lists: list[list[str]], known: dict[str, int], own: list[str]) -> list[float]:
    """nDCG@10, важные новости, доля новостей не о компании и число общих со своей лентой, в среднем по спискам."""
    rows = []
    for ids in lists:
        places = [known.get(news_id, 0) for news_id in ids]
        rows.append((metrics.ndcg_at_k(ids, known, 10), sum(grade >= metrics.RELEVANT_FROM for grade in places),
                     places.count(0) / len(places), len(set(ids) & set(own))))
    return [sum(column) / len(rows) for column in zip(*rows)]


def _difference(own: list[float], other: list[float]) -> str:
    return "{:+.3f} ({:+.3f}…{:+.3f})".format(*metrics.paired_bootstrap_difference(other, own))


def search_table(asked: dict[str, dict], judged: Grades, new: Grades) -> list[str]:
    """Лучший порядок для запроса считается по новостям обеих десяток. Запрос, где все они не о компании, не
    сравнивается. Два запроса одной компании усредняются."""
    tops = {name: {key: [found[name] for found in by_query.values()] for key, by_query in asked.items()}
            for name in (WITH, WITHOUT)}
    grades, taken, missing = known_of(tops, judged, new)
    rows: dict[str, dict[str, list]] = {WITH: {}, WITHOUT: {}}
    for key, by_query in asked.items():
        for found in by_query.values():
            pool = {news_id: grades[key].get(news_id, 0) for news_id in {*found[WITH], *found[WITHOUT]}}
            for name in rows if any(pool.values()) else ():
                values = measure([found[name]], pool, found["titled"])
                rows[name].setdefault(key, []).append([*values, len(found[name])])
    order = sorted(rows[WITH])
    ndcg = {name: [sum(row[0] for row in rows[name][key]) / len(rows[name][key]) for key in order] for name in rows}
    p = metrics.paired_permutation_test(ndcg[WITH], ndcg[WITHOUT])
    lines = ["", "## Поиск по словам", "",
             f"Запросов {sum(map(len, asked.values()))}, по два на компанию. Сравнить порядок можно на "
             f"{sum(map(len, rows[WITH].values()))} из них, компаний {len(order)}: у остальных в обеих десятках нет ни "
             f"одной новости о компании. Новых оценок судьи: {taken}, пар без оценки: {missing}.", "",
             "| Порядок найденных новостей | nDCG@10 (95% интервал) | разность (95% интервал) | p | важных в десятках "
             "| не о компании | запрос в заголовке |", "|---" * 7 + "|"]
    for name, by_company in rows.items():
        several, (low, high) = sum(by_company.values(), []), metrics.bootstrap_interval(ndcg[name])
        places = sum(row[4] for row in several)
        lines.append(f"| {name} | {sum(ndcg[name]) / len(order):.3f} ({low:.3f}–{high:.3f}) | "
                     f"{'–' if name == WITH else _difference(ndcg[WITH], ndcg[name])} | "
                     f"{'–' if name == WITH else report._p(p)} | {sum(row[1] for row in several):g} | "
                     f"{sum(row[2] * row[4] for row in several) / places:.0%} | "
                     f"{sum(row[3] for row in several) / places:.0%} |")
    return lines


def write(profiles, found: Feeds, judged: Grades, new: Grades, asked: dict | None = None) -> str:
    """В идеальной ленте есть и новые оценки, поэтому nDCG своей ленты может отличаться от основной таблицы."""
    grades, taken, missing = known_of(found, judged, new)
    order = sorted(key for key, known in grades.items() if any(known.values()))
    table = {name: {key: measure(by_company[key], grades[key], found[OWN][key][0]) for key in order}
             for name, by_company in found.items()}
    ndcg = {name: [table[name][key][0] for key in order] for name in table}
    p = metrics.holm({name: metrics.paired_permutation_test(ndcg[OWN], ndcg[name]) for name in PLANNED})
    lines = ["# Своя лента, лента соседа и общая лента", "",
             f"M3 на {SET}, {len(order)} компании, веса одни и те же. Новых оценок судьи: "
             f"{taken}, пар без оценки: {missing}, они считаются неважными.",
             "",
             "| Лента | nDCG@10 (95% интервал) | разность со своей (95% интервал) | p, Холм | важных в десятках "
             "| не о компании | общих новостей со своей, из 10 |", "|---" * 7 + "|"]
    for name, rows in table.items():
        low, high = metrics.bootstrap_interval(ndcg[name])
        _, useful, alien, same = zip(*rows.values())
        lines.append(f"| {name} | {sum(ndcg[name]) / len(order):.3f} ({low:.3f}–{high:.3f}) | "
                     f"{'–' if name == OWN else _difference(ndcg[OWN], ndcg[name])} | "
                     f"{report._p(p[name]) if name in p else '–'} | {sum(useful):g} | {sum(alien) / len(order):.0%} | "
                     f"{'–' if name == OWN else format(sum(same) / len(order), '.1f')} |")
    pairs = list(zip(ndcg[OWN], ndcg[NEIGHBOUR]))
    close = {key: others for key, others in neighbours(profiles, 2).items() if others and key in order}
    near = [measure([found[OWN][other][0] for other in others], grades[key], found[OWN][key][0])[0]
            for key, others in close.items()]
    mine = [table[OWN][key][0] for key in close]
    lines += ["", f"Своя лента лучше ленты соседа у {sum(a > b for a, b in pairs)} компаний, хуже у "
              f"{sum(a < b for a, b in pairs)}.", "",
              f"Прямые конкуренты (первые две цифры ОКВЭД те же), компаний {len(close)}: своя лента "
              f"{sum(mine) / len(close):.3f}, лента конкурента {sum(near) / len(close):.3f}, разность "
              f"{_difference(mine, near)}.", "",
              "| Компания | соседи | " + " | ".join(table) + " |", "|---" * (len(table) + 2) + "|"]
    names = neighbours(profiles)
    lines += [f"| {profiles[key].name} | {', '.join(profiles[other].name for other in names[key])} | "
              + " | ".join(f"{table[name][key][0]:.2f}" for name in table) + " |" for key in order]
    text = "\n".join([*lines, *(search_table(asked, judged, new) if asked else []), ""])
    (report.RESULTS / "personal.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge", action="store_true", help="построить ленты и выдачу поиска, оценить новые пары")
    args = parser.parse_args()
    profiles, runs = load_profiles(), report.read_runs(SET)
    judged = {feed[0]: known for feed, known in report.read_labeled(SET)[1].items()}
    data = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {"common": [], "grades": {}}
    if args.judge:
        items, _, end = load_set(report.SLICES / f"{SET}.json")
        data["common"] = common_feed(profiles, items, end)
        data["search"] = {key: searches(company, items, end) for key, company in profiles.items()}
        tops = {name: {key: [news_id for ids in lists for news_id in ids] for key, lists in by_company.items()}
                for name, by_company in feeds(profiles, runs, data["common"]).items()}
        tops |= {name: {key: [news_id for found in by_query.values() for news_id in found[name]]
                        for key, by_query in data["search"].items()} for name in (WITH, WITHOUT)}
        assess(tops, judged, data["grades"])
        SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    print(write(profiles, feeds(profiles, runs, data["common"]), judged, data["grades"], data.get("search")))


if __name__ == "__main__":
    main()
