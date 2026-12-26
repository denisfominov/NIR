"""Отличает ли модель новости с последствиями для компании от фона. Пишет `results/impact.md`.

    uv run python -m backend.eval.impact                # нужна языковая модель, около часа

Сервис по нажатию спрашивает модель, что новость значит для компании: риск, возможность или фон
(`backend/match/impact.py`). Здесь проверяется, можно ли спрашивать ее обо всех новостях ленты заранее. Для этого
риски и возможности должны встречаться среди важных новостей намного чаще, чем среди остальных. Пары берутся только из
dev: все важные по оценке судьи, случайные неважные из первых десяток M3 и M4 и вся выборка, оцененная человеком.
Границы приемки записаны в журнал (`data/labels/README.md`) до запуска, промпт по этим парам не подбирается.
"""

import argparse
import random
from collections import Counter
from contextlib import closing

from backend.company.load import load_profiles
from backend.eval import judge, labels, report
from backend.eval.metrics import RELEVANT_FROM
from backend.llm.client import make_client
from backend.match import impact
from backend.news.store import connect

SET = "dev"
UNIMPORTANT = 150
CAUGHT, NOISE = 0.70, 0.35                            # доля рисков и возможностей: у важных не ниже, у прочих не выше
SIGNAL = ("risk", "opportunity")


def choose(seed: str = "impact") -> list[tuple[str, str, int]]:
    """Пары судьи: (компания, новость, оценка). Все важные и `UNIMPORTANT` неважных из первых десяток M3 и M4."""
    _, judged, _ = report.read_labeled(SET)
    runs = report.read_runs(SET)["methods"]
    important = [(feed[0], news, grade) for feed, known in sorted(judged.items())
                 for news, grade in sorted(known.items()) if grade >= RELEVANT_FROM]
    shown = {(feed[0], news, judged[feed][news]) for feed in runs if feed in judged
             for method in (report.REFERENCE, report.LLM_METHOD) for news in runs[feed][method][:10]
             if judged[feed].get(news, RELEVANT_FROM) < RELEVANT_FROM}
    return important + random.Random(seed).sample(sorted(shown), min(UNIMPORTANT, len(shown)))


def by_human() -> list[tuple[str, str, int]]:
    return [(path.stem, news, grade) for path in sorted((report.LABELS / f"{SET}-check").glob("*.csv"))
            for news, grade in labels.read_labels(path).items()]


def assess(pairs, client, conn) -> dict[tuple[str, str], str]:
    """Что ответила модель о каждой паре. Ответ без подтвержденной цитаты – «без цитаты»."""
    companies = load_profiles()
    found: dict[tuple[str, str], str] = {}
    for number, (company, news) in enumerate(pairs, 1):
        item = judge.load_news(conn, news)
        if item:
            found[company, news] = impact.assess(client, companies[company], item).get("kind", "без цитаты")
        if number % 20 == 0:
            print(f"{number} из {len(pairs)}", flush=True)
    return found


def share(kinds: list[str]) -> float:
    return sum(kind in SIGNAL for kind in kinds) / len(kinds) if kinds else 0.0


def table(pairs, found) -> list[str]:
    lines = ["| Оценка | пар | риск | возможность | фон | без цитаты | доля рисков и возможностей |",
             "|---|---|---|---|---|---|---|"]
    for grade in sorted({grade for *_, grade in pairs}):
        kinds = [found[company, news] for company, news, known in pairs if known == grade and (company, news) in found]
        count = Counter(kinds)
        lines.append(f"| {grade} | {len(kinds)} | {count['risk']} | {count['opportunity']} | {count['info']} | "
                     f"{count['без цитаты']} | {share(kinds):.0%} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    judged, human = choose(), by_human()
    pairs = list(dict.fromkeys((company, news) for company, news, _ in judged + human))
    with closing(connect()) as conn:
        found = assess(pairs, make_client(), conn)
    kinds = {part: [found[company, news] for company, news, grade in judged
                    if (grade >= RELEVANT_FROM) == part and (company, news) in found] for part in (True, False)}
    caught, noise = share(kinds[True]), share(kinds[False])
    passed = caught >= CAUGHT and noise <= NOISE
    text = ["# Последствия новости для компании: риск, возможность или фон", "",
            f"Срез {SET}, промпт `{impact.PROMPT_VERSION}`. Записано до запуска: оценивать всю ленту заранее "
            f"можно, если риском или возможностью названы не меньше {CAUGHT:.0%} важных новостей и не больше "
            f"{NOISE:.0%} неважных.",
            "", f"Важные: {caught:.0%} из {len(kinds[True])}, неважные: {noise:.0%} из {len(kinds[False])}. "
            f"Граница {'пройдена' if passed else 'не пройдена'}.", "",
            "## По оценкам судьи", "", *table(judged, found), "",
            "Неважные новости взяты случайно из первых десяток M3 и M4, поэтому таблица говорит о ленте, которую видит "
            "пользователь, а не обо всех новостях.", "",
            "## По оценкам человека", "", *table(human, found), ""]
    (report.RESULTS / "impact.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
