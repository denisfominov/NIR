"""Насколько лента по автоматическому профилю хуже, чем по проверенному. Пишет `results/drafts.md`.

    uv run python -m backend.eval.drafts --profiles     # собрать черновики 24 компаний: сеть и модель, около часа
    uv run python -m backend.eval.drafts                # построить ленты и оценить новые новости моделью-судьей

Для компаний эксперимента сервис собирает профиль заново, будто их добавил пользователь, и ничего в нем не правит. Если
сфера не определилась, она берется из проверенного профиля: без нее форма не сохраняет профиль и просит выбрать самому.
«черновик» – реестр ФНС, Википедия с Викиданными и справочник отрасли; «с чтением» – то же и факты, которые модель
выписала с сайта и из статьи. По каждому профилю строится лента M3 на dev, как в сервисе. Новости, которых нет в
разметке dev, оценивает тот же судья по проверенному профилю. Их оценки лежат в `results/drafts.json` отдельно от
разметки, основные таблицы от них не меняются.
"""

import argparse
import json
from contextlib import closing

from fastapi import HTTPException

from backend.company import catalog, draft, registry, store
from backend.company.load import load_profiles
from backend.company.schema import FACT_GROUPS, CompanyProfile
from backend.config import get_settings
from backend.eval import judge, metrics, report
from backend.eval.profile_sources import INN, card
from backend.eval.slice import load_set, week_label
from backend.llm.client import LLMUnavailable, make_client
from backend.match.text import PhraseMatcher
from backend.news.store import connect
from backend.service import companies, feed

SET = "dev"
SAVED = report.RESULTS / "drafts.json"
CHECKED, QUICK, READ = "проверенный профиль", "черновик", "с чтением"
CHOSEN = "сфера выбрана вручную"
FAILED = 20                                           # столько ответов судьи может оборваться


def with_read(found: dict, read: dict) -> dict:
    """То же, что делает форма: факты с сайта и из статьи добавляются, а догадка по отрасли, которая подтвердилась,
    заменяется."""
    merged, told = dict(found), {fact["value"].lower() for facts in read["facts"].values() for fact in facts}
    for group, facts in read["facts"].items():
        ours = found.get(group, [])
        merged[group] = [fact for fact in ours if fact["source"] != "industry"] + facts + [
            fact for fact in ours if fact["source"] == "industry" and fact["value"].lower() not in told]
    known = {source["id"] for source in read["sources"]}
    return merged | {"countries": read["countries"], "operating_regions": read["operating_regions"],
                     "sources": [one for one in found["sources"] if one["id"] not in known] + read["sources"]}


def with_sphere(found: dict, okved: str) -> dict:
    """Черновик после выбора сферы в форме: добавляются ее темы и типичные факты, найденное остается."""
    topics = [{"key": key, "reason": "типично для отрасли", "source": "registry"}
              for key in catalog.topics(okved)]
    found = {**found, "okved": okved, "topics": topics}
    for group, facts in companies.typical_facts(okved).items():
        told = {fact["value"].lower() for fact in found.get(group, [])}
        found[group] = found.get(group, []) + [fact for fact in facts if fact["value"].lower() not in told]
    return found


def build() -> dict[str, dict[str, dict]]:
    """Черновики всех компаний. Сайт читается, только если сервис сделал бы это без пользователя."""
    ready: dict[str, dict[str, dict]] = {QUICK: {}, READ: {}, CHOSEN: {}}
    for company in load_profiles().values():
        inn = company.inn or INN[company.id]
        card(registry.tidy(registry.record(inn).title))       # дождаться Википедии, дальше статья берется из памяти
        found = companies.new_company(inn)
        article, site = found.pop("article"), found.pop("site")
        found.pop("hint")
        if not found["okved"]:
            found = with_sphere(found, company.okved)
            ready[CHOSEN][company.id] = company.okved
        found.pop("competitors", None)                        # в проверенных профилях их нет
        if not site:
            site, sure = draft.find_site(found["name"], inn)
            site = site if sure else ""
        ready[QUICK][company.id] = store.check(found).model_dump(mode="json", exclude_defaults=True)
        try:
            known = [phrase for group in FACT_GROUPS for fact in found.get(group, []) if fact["source"] != "industry"
                     for phrase in (fact["value"], *fact["terms"])]
            asked = companies.Site(name=found["name"], site=site, article=article, known=known)
            read = companies.facts_from_site(asked)
            found = with_read(found, read)
        except HTTPException as error:                    # читать нечего: у пользователя остался бы черновик
            print(f"{company.name}: {error.detail}")
        ready[READ][company.id] = store.check(found).model_dump(mode="json", exclude_defaults=True)
        print(company.name, {group: len(found.get(group, [])) for group in FACT_GROUPS}, flush=True)
    return ready


def covered(found: CompanyProfile, checked: CompanyProfile) -> int:
    """Сколько фактов проверенного профиля есть в черновике: в той же группе одна из фраз факта встречается среди фраз
    черновика или наоборот."""
    count = 0
    for group in FACT_GROUPS:
        ours = [phrase for fact in getattr(found, group) for phrase in (fact.value, *fact.terms)]
        for fact in getattr(checked, group):
            theirs = [fact.value, *fact.terms]
            count += bool(ours) and bool(PhraseMatcher({"": theirs}).find(" . ".join(ours))
                                         or PhraseMatcher({"": ours}).find(" . ".join(theirs)))
    return count


def top(company: CompanyProfile, news, end) -> list[str]:
    """Первая десятка ленты «По профилю», как в сервисе: неподтвержденные факты отрасли весят вдвое меньше."""
    found = feed.METHODS["profile"](company, news, end, None)
    return [entry["id"] for entry in feed.by_feedback(found, feed.guess_weights(company))[:10]]


def assess(tops: dict, judged: dict, saved: dict) -> dict[str, dict[str, int]]:
    """Оценки судьи новостям, которых нет в разметке. Уже полученные берутся из файла. Если сервер оборвал ответ, пара
    остается без оценки, как и в разметке dev."""
    profiles, client, failed = load_profiles(), make_client(model=get_settings().judge_model), 0
    with closing(connect()) as conn:
        for found in tops.values():
            for company, news_ids in found.items():
                known = saved.setdefault(company, {})
                for news_id in news_ids:
                    if news_id in judged[company] or news_id in known:
                        continue
                    item = judge.load_news(conn, news_id)
                    week = week_label(report.SLICES / f"{SET}.json", item["published_at"] or item["fetched_at"])
                    try:
                        grade, _ = judge.grade(client, profiles[company], item, week)
                    except LLMUnavailable:
                        failed += 1
                        if failed > FAILED:               # не одна новость, а сам сервер
                            raise
                        continue
                    if grade is not None:
                        known[news_id] = grade
    return saved


def write(data: dict, judged: dict, words: dict[str, list[str]]) -> str:
    """Таблица по трем профилям и BM25 (`words` – его ленты из основного расчета). Идеальная лента считается по всем
    оценкам, поэтому nDCG проверенного профиля может немного отличаться от основной таблицы dev."""
    grades = {company: known | data["grades"].get(company, {}) for company, known in judged.items()}
    order = sorted(company for company, known in grades.items() if any(known.values()))
    scores = {name: [metrics.ndcg_at_k(found[company], grades[company], 10) for company in order]
              for name, found in data["tops"].items()}
    checked = {key: company for key, company in load_profiles().items() if key in data["tops"][CHECKED]}
    rows = []
    total = sum(len(getattr(company, group)) for company in checked.values() for group in FACT_GROUPS)
    empty = {(company, news_id) for found in data["tops"].values() for company, ids in found.items() for news_id in ids
             if news_id not in grades[company]}
    for name, found in data["tops"].items():
        places = [grades[company].get(news_id, 0) for company, ids in found.items() for news_id in ids]
        same = [len(set(ids) & set(data["tops"][CHECKED][company])) for company, ids in found.items()]
        diff, facts = "–", total
        if name != CHECKED:
            facts = sum(covered(CompanyProfile.model_validate(data["profiles"][name][company]), profile)
                        for company, profile in checked.items())
            mean, low, high = metrics.paired_bootstrap_difference(scores[name], scores[CHECKED])
            diff = f"{mean:+.3f} ({low:+.3f}…{high:+.3f})"
        useful = sum(grade >= metrics.RELEVANT_FROM for grade in places)
        rows.append(f"| {name} | {facts} | {sum(scores[name]) / len(order):.3f} | {diff} | {useful} | "
                    f"{places.count(0) / len(places):.0%} | {sum(same) / len(same):.1f} |")
    baseline = sum(metrics.ndcg_at_k(words[company], grades[company], 10) for company in order) / len(order)
    mean, low, high = metrics.paired_bootstrap_difference(scores[READ], scores[QUICK])
    chosen = ", ".join(checked[key].name for key in data.get("chosen", {})) or "таких нет"
    lines = ["# Лента по автоматическому профилю", "",
             f"M3 на {SET}, {len(order)} компании, судья прежний. Черновики не правил никто. Сфера не определилась и "
             f"взята из проверенного профиля: {chosen}. "
             f"Новостей без оценки судьи: {len(empty)}, они считаются неважными.", "",
             f"| Профиль | найдено фактов из {total} | nDCG@10 | разность с проверенным (95% интервал) | "
             "важных в десятках | не о компании | общих новостей с лентой по проверенному, из 10 |",
             "|---" * 7 + "|", *rows, "",
             f"BM25 по описанию из проверенного профиля при тех же оценках: {baseline:.3f}. "
             f"С чтением против черновика: {mean:+.3f} ({low:+.3f}…{high:+.3f}).", "",
             "| Компания | " + " | ".join(scores) + " |", "|---" * (len(scores) + 1) + "|"]
    for i, company in enumerate(order):
        places = " | ".join(f"{found[i]:.2f}" for found in scores.values())
        lines.append(f"| {checked[company].name} | {places} |")
    text = "\n".join([*lines, ""])
    (report.RESULTS / "drafts.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profiles", action="store_true", help="собрать черновики заново")
    args = parser.parse_args()
    data = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {"grades": {}}
    if args.profiles:
        data["profiles"] = build()
        data["chosen"] = data["profiles"].pop(CHOSEN)
        SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    news, _, end = load_set(report.SLICES / f"{SET}.json")
    _, by_feed, _ = report.read_labeled(SET)
    judged = {company: known for (company, _), known in by_feed.items()}
    sets = {CHECKED: load_profiles()} | {
        name: {company: CompanyProfile.model_validate(raw) for company, raw in found.items()}
        for name, found in data["profiles"].items()}
    data["tops"] = {name: {company: top(profile, news, end) for company, profile in found.items()}
                    for name, found in sets.items()}
    data["grades"] = assess(data["tops"], judged, data["grades"])
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    words = {feed[0]: by_method["M1 BM25"] for feed, by_method in report.read_runs(SET)["methods"].items()}
    print(write(data, judged, words))


if __name__ == "__main__":
    main()
