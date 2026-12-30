"""Что будет с компаниями, под которые сервис не настраивался. Пишет `results/others.md`, база и модели не нужны.

    uv run python -m backend.eval.others

60 компаний взяты случайно: 40 из статей русской Википедии о компаниях России и 20 из реестра отчетности ФНС, половина
этих 20 – с выручкой меньше миллиарда рублей. На 30 разбирались ошибки, 30 отложены до конца. 24 компании эксперимента
прошли тот же путь для сравнения: черновик профиля собран автоматически, и его никто не правил.

Лента сервиса строится по новостям 24–26.12.2026 и сравнивается с BM25. Важность оценивает модель-судья. Она видит
описание компании из Википедии или реестра, а не черновик: иначе ошибка черновика стала бы и ошибкой судьи. nDCG здесь
не подходит: у большинства небольших компаний важных новостей за три дня нет, и лента из одного фона получила бы 1.
Поэтому главное число – доля новостей о компании в первой десятке.
"""

import json

from scipy.stats import binomtest

from backend.eval import metrics, report

SAVED = report.RESULTS / "others.json"
PARTS = {"own": "компании эксперимента", "tune": "случайные, разбор ошибок", "held": "случайные, отложенные"}
FEEDS = {"BM25": "BM25", "words": "сервис, отрасль по словам", "model": "сервис, отрасль по описанию"}


def right(company: dict, way: str) -> bool:
    return company[way] in company["industry"]


def about(data: dict, name: str, feed: str) -> float:
    """Доля новостей о компании среди десяти мест: короткая лента теряет на пустых."""
    return sum(data["grades"][name].get(news_id, 0) > 0 for news_id in data["feeds"][name][feed]) / 10


def industries(companies: list[dict]) -> list[str]:
    """Верна ли отрасль у компаний из Википедии. У компаний из реестра ее дает код ОКВЭД, а компании эксперимента
    проверяет `profile_sources`."""
    lines = ["| Компании | Сколько | Отрасль верна: по словам | по описанию | p |", "|---" * 5 + "|"]
    for part in ("tune", "held"):
        title, found = PARTS[part], [one for one in companies if one["part"] == part and one["kind"] == "wiki"]
        better, worse = (sum(right(one, way) and not right(one, other) for one in found)
                         for way, other in (("model", "words"), ("words", "model")))
        p = binomtest(better, better + worse).pvalue if better + worse else 1.0
        lines.append(f"| {title} | {len(found)} | {sum(right(one, 'words') for one in found)} | "
                     f"{sum(right(one, 'model') for one in found)} | {p:.3f} |")
    return lines


def feeds(data: dict) -> list[str]:
    lines = ["| Компании | Лента | Не о компании | Важных новостей | Доля новостей о компании: разность с BM25 "
             "(95% интервал) |", "|---" * 5 + "|"]
    for part, title in PARTS.items():
        names = [one["name"] for one in data["companies"] if one["part"] == part and one["name"] in data["feeds"]]
        plain = [about(data, name, "BM25") for name in names]
        for feed, label in FEEDS.items() if names else ():
            grades = [data["grades"][name].get(news_id, 0) for name in names for news_id in data["feeds"][name][feed]]
            gap = "–"
            if feed != "BM25":
                ours = [about(data, name, feed) for name in names]
                diff, low, high = metrics.paired_bootstrap_difference(ours, plain)
                p = metrics.paired_permutation_test(ours, plain)
                gap = f"{diff:+.2f} ({low:+.2f}…{high:+.2f}), p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}"
            lines.append(f"| {title}, {len(names)} | {label} | {grades.count(0) / len(grades):.0%} | "
                         f"{sum(grade >= metrics.RELEVANT_FROM for grade in grades)} | {gap} |")
    return lines


def write() -> str:
    data = json.loads(SAVED.read_text(encoding="utf-8"))
    empty = [name for name, found in data["feeds"].items() if not found["model"]]
    text = "\n".join(["# Компании, под которые сервис не настраивался", "",
                      f"Новости 24–26.12.2026, пар с оценкой судьи: {sum(map(len, data['grades'].values()))}.", "",
                      *industries(data["companies"]), "", *feeds(data), "",
                      f"Реестр ФНС не ответил, и ленты нет: {', '.join(empty) or 'таких компаний нет'}.", ""])
    (report.RESULTS / "others.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
