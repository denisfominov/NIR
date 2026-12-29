"""Лучше ли профиль, если читать сайт компании подробно. Пишет `results/sites.json` и `results/sites.md`.

    uv run python -m backend.eval.sites --feeds       # ленты по пяти профилям, около двух часов
    uv run python -m backend.eval.sites --grade       # оценки судьи новостям, у которых их нет
    uv run python -m backend.eval.sites               # таблица

Профили «черновик» и «с чтением» берутся из `results/drafts.json`: с сайта читались шесть страниц, так сервис делает и
сейчас. В `results/sites.json` лежат профили по подробному чтению: до 40 страниц сайта и выбор шести главных фактов в
разделе. Лента по ним вышла хуже, поэтому кода подробного чтения в сервисе нет. Профили никто не правит. Ленты строятся
как в сервисе, с проверкой связи, новости оценены по проверенному профилю. Условия записаны в журнале разметки.
"""

import argparse
import json
from contextlib import closing

from backend.company.load import load_profiles
from backend.company.schema import FACT_GROUPS, CompanyProfile
from backend.config import get_settings
from backend.eval import drafts, judge, metrics, report
from backend.eval.service_check import ServiceRanker
from backend.eval.slice import load_set, week_label, weeks
from backend.llm.client import LLMUnavailable, make_client
from backend.news.store import connect

SAVED = report.RESULTS / "sites.json"
CHECKED, QUICK, READ, DEEP = drafts.CHECKED, drafts.QUICK, drafts.READ, "с подробным чтением сайта"
MIXED = "сайт подробно, остальные факты без выбора"
MORE = ("depth.json", "drafts.json")                       # там есть оценки того же судьи по тому же тексту


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def mixed(read: dict, deep: dict) -> dict:
    """Факты сайта из подробного чтения, факты Википедии и новостей из прежнего."""
    sources = {one["id"]: one for one in [*deep.get("sources", []), *read.get("sources", [])]}
    found = read | {"sources": list(sources.values())}
    for group in FACT_GROUPS:
        facts = [one for one in read.get(group, []) if one["source"] != "site"]
        known = {one["value"].lower() for one in facts}
        found[group] = facts + [one for one in deep.get(group, []) if one["source"] == "site"
                                and one["value"].lower() not in known]
    return found


def variants(data: dict, before: dict) -> dict[str, dict[str, CompanyProfile]]:
    ready = {QUICK: before["profiles"][QUICK], READ: before["profiles"][READ], DEEP: data["profiles"],
             MIXED: {cid: mixed(before["profiles"][READ][cid], one) for cid, one in data["profiles"].items()}}
    return {CHECKED: load_profiles()} | {name: {cid: CompanyProfile.model_validate(one) for cid, one in found.items()}
                                         for name, found in ready.items()}


def feeds(data: dict, before: dict) -> None:
    items, start, end = load_set(report.SLICES / "dev.json")
    (_, now), = weeks(start, end)
    ranker = ServiceRanker(make_client())
    for name, found in variants(data, before).items():
        ready = data["tops"].setdefault(name, {})
        for cid, company in found.items():
            if cid not in ready:
                ready[cid] = ranker(company, items, now)
                save(data)
        print(name, len(ready), flush=True)


def graded(data: dict) -> dict[str, dict[str, int]]:
    """Все оценки судьи по проверенным профилям: разметка dev, прежние расчеты и новые."""
    found = {cid: dict(known) for (cid, _), known in report.read_labeled("dev")[1].items()}
    for extra in (*(json.loads((report.RESULTS / name).read_text(encoding="utf-8"))["grades"] for name in MORE),
                  data["grades"]):
        for cid, known in extra.items():
            for news_id, value in known.items():
                if value is not None:
                    found[cid].setdefault(news_id, value)
    return found


def grade(data: dict) -> None:
    client, profiles, known = make_client(model=get_settings().judge_model), load_profiles(), graded(data)
    with closing(connect()) as conn:
        for cid, company in profiles.items():
            for news_id in sorted({i for ready in data["tops"].values() for i in ready[cid]} - set(known[cid])):
                item = judge.load_news(conn, news_id)
                week = week_label(report.SLICES / "dev.json", item["published_at"])
                try:
                    data["grades"].setdefault(cid, {})[news_id], _ = judge.grade(client, company, item, week)
                except LLMUnavailable:
                    continue
                save(data)


def write(data: dict, before: dict) -> str:
    grades, profiles = graded(data), variants(data, before)
    order = sorted(cid for cid, known in grades.items() if any(known.values()))
    scores = {name: [metrics.ndcg_at_k(ready[cid], grades[cid], 10) for cid in order]
              for name, ready in data["tops"].items()}
    lines = ["# Подробное чтение сайта компании", "",
             f"Лента сервиса на dev, компаний {len(order)}, профили никто не правил. С сайта взяты факты у "
             f"{sum(any(f['source'] == 'site' for g in FACT_GROUPS for f in one.get(g, [])) for one in data['profiles'].values())} "  # noqa: E501
             "компаний.", "",
             "| Профиль | найдено фактов проверенного | nDCG@10 | разность с прежним чтением (95% интервал) | p | "
             "важных | не о компании |", "|---" * 7 + "|"]
    for name, values in scores.items():
        versus = "– | –"
        if name != READ:
            mean, low, high = metrics.paired_bootstrap_difference(values, scores[READ])
            versus = (f"{mean:+.3f} ({low:+.3f}…{high:+.3f}) | "
                      f"{metrics.paired_permutation_test(values, scores[READ]):.3f}")
        shown = [grades[cid].get(i) for cid in order for i in data["tops"][name][cid]]
        facts = sum(drafts.covered(profiles[name][cid], profiles[CHECKED][cid]) for cid in order)
        lines.append(f"| {name} | {facts} | {sum(values) / len(values):.3f} | {versus} | "
                     f"{sum((one or 0) >= metrics.RELEVANT_FROM for one in shown)} | "
                     f"{shown.count(0) / len(shown):.0%} |")
    text = "\n".join([*lines, ""])
    (report.RESULTS / "sites.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for step in ("feeds", "grade"):
        parser.add_argument(f"--{step}", action="store_true")
    args, before = parser.parse_args(), json.loads(drafts.SAVED.read_text(encoding="utf-8"))
    data = json.loads(SAVED.read_text(encoding="utf-8"))
    if args.feeds:
        feeds(data, before)
    elif args.grade:
        grade(data)
    else:
        print(write(data, before))


if __name__ == "__main__":
    main()
