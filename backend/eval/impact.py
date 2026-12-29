"""Отличает ли разбор влияния важные новости от остальных. Пишет `results/impact.md`.

    uv run python -m backend.eval.impact                # нужна языковая модель, до двух часов
    uv run python -m backend.eval.impact --steps        # действия у важных новостей, `results/steps.md`, 10 минут

В режиме «Разбор влияния» модель продумывает, на чем компания выиграет и на чем потеряет, и ставит силу влияния от 0 до
3 (`backend/match/impact.py`). Правильность самого рассуждения здесь не проверяется, только то, что заметное влияние
(сила 2 или 3) модель находит у важных новостей намного чаще, чем у остальных. Пары берутся только из dev: все важные
по оценке судьи, случайные неважные из первых десяток M3 и M4 и вся выборка, оцененная человеком. Границы приемки
записаны в журнал (`data/labels/README.md`) до запуска.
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
CAUGHT, NOISE = 0.70, 0.35                            # доля новостей с заметным влиянием: у важных, у остальных
NOTICEABLE = 2                                        # сила, с которой влияние считается заметным
KINDS = {"opportunity": "выигрыш", "risk": "потери", "both": "и то и другое", "none": "влияния нет"}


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


def assess(pairs, client, conn) -> dict[tuple[str, str], tuple[str, int]]:
    """Что модель ответила о каждой паре: вид и сила влияния."""
    companies = load_profiles()
    found: dict[tuple[str, str], tuple[str, int]] = {}
    for number, (company, news) in enumerate(pairs, 1):
        item = judge.load_news(conn, news)
        if item:
            answer = impact.ask(client, companies[company], item)
            found[company, news] = answer["kind"], answer["strength"]
        if number % 20 == 0:
            print(f"{number} из {len(pairs)}", flush=True)
    return found


def share(answers: list[tuple[str, int]]) -> float:
    """Доля новостей с заметным влиянием."""
    return sum(strength >= NOTICEABLE for _, strength in answers) / len(answers) if answers else 0.0


def table(pairs, found) -> list[str]:
    lines = [f"| Оценка | пар | {' | '.join(KINDS.values())} | доля с заметным влиянием |", "|---" * 7 + "|"]
    for grade in sorted({grade for *_, grade in pairs}):
        answers = [found[company, news] for company, news, known in pairs
                   if known == grade and (company, news) in found]
        count = Counter(kind for kind, _ in answers)
        lines.append(f"| {grade} | {len(answers)} | {' | '.join(str(count[kind]) for kind in KINDS)} | "
                     f"{share(answers):.0%} |")
    return lines


def steps(client, conn) -> str:
    """Какие действия сервис предлагает компании по важным новостям. Полезны ли они, решает человек по списку."""
    companies, rows, given, analysed = load_profiles(), [], 0, 0
    for company, news, grade in choose():
        item = judge.load_news(conn, news) if grade >= RELEVANT_FROM else None
        if item is None:
            continue
        answer = impact.assess(client, companies[company], item)
        analysed += any(answer[side] for side in impact.SIDES)
        given += bool(answer["do"])
        rows += [f"| {companies[company].name} | {item['title'].replace('|', '/')} | {impact.SIDES[step['side']]} | "
                 f"{step['what']} |" for step in answer["do"]]
    text = "\n".join([
        "# Что сервис предлагает сделать", "",
        f"Важные новости {SET} по оценке судьи. Возможность или риск найдены у {analysed}, действие показано у "
        f"{given}. В остальных случаях модель ничего не предложила или ответ не прошел проверку.",
        "", "| Компания | Новость | К чему относится | Действие |", "|---|---|---|---|", *rows, ""])
    (report.RESULTS / "steps.md").write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", action="store_true", help="только действия у важных новостей")
    if parser.parse_args().steps:
        with closing(connect()) as conn:
            print(steps(make_client(), conn))
        return
    judged, human = choose(), by_human()
    pairs = list(dict.fromkeys((company, news) for company, news, _ in judged + human))
    with closing(connect()) as conn:
        found = assess(pairs, make_client(), conn)
    answers = {part: [found[company, news] for company, news, grade in judged
                      if (grade >= RELEVANT_FROM) == part and (company, news) in found] for part in (True, False)}
    caught, noise = share(answers[True]), share(answers[False])
    passed = caught >= CAUGHT and noise <= NOISE
    text = ["# Разбор влияния: находит ли модель последствия у важных новостей чаще, чем у остальных", "",
            f"Срез {SET}, промпт `{impact.PROMPT_VERSION}`. Записано до запуска: по силе влияния можно судить о "
            f"важности новости, если влияние заметно (сила {NOTICEABLE} или 3) не меньше чем у {CAUGHT:.0%} важных "
            f"новостей и не больше чем у {NOISE:.0%} неважных.",
            "", f"Важные: {caught:.0%} из {len(answers[True])}, неважные: {noise:.0%} из {len(answers[False])}. "
            f"Граница {'пройдена' if passed else 'не пройдена'}.", "",
            "## По оценкам судьи", "", *table(judged, found), "",
            "Неважные новости взяты случайно из первых десяток M3 и M4, поэтому таблица говорит о ленте, которую видит "
            "пользователь, а не обо всех новостях.", "",
            "## По оценкам человека", "", *table(human, found), ""]
    (report.RESULTS / "impact.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
