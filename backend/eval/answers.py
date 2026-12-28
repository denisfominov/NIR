"""Верно ли сервис отвечает на вопросы, когда ответ известен заранее. Пишет `results/answers.json` и `answers.md`.

    NEWS_DB_PATH=news-eval.db uv run python -m backend.eval.answers --ask    # нужны обе модели, около 40 минут
    uv run python -m backend.eval.answers                                    # только таблица, без базы и моделей

Вопросы составлены по новостям dev, в заголовке которых одно число: «Торговым сетям могут ввести лимит в 20%...».
Модель-судья спрашивает об этом числе и не называет его. Сервис отвечает как на странице: сам отбирает восемь новостей и
пишет утверждения с цитатами. Верен ответ, в котором есть это число, сверяет его код.

Второй раз тот же вопрос задается без новостей, где это число встречается. Верного ответа тогда взять неоткуда, и сервис
должен написать, что его нет.

Вопрос повторяет слова заголовка, найти по нему новость легко. Поэтому судья переписывает его другими словами, и для
такого вопроса проверяется первый шаг: попала ли новость с ответом в восемь, которые прочитает модель.
"""

import argparse
import json
import re

from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import metrics, report
from backend.eval.slice import load_set
from backend.llm.client import LLMUnavailable, make_client, parse_json
from backend.match import ask
from backend.match.quotes import NUMBER, numbers, tidy
from backend.match.score import rank
from backend.match.search import search
from backend.match.tags import news_text
from backend.service import feed

SET, EACH, DEPTH = "dev", 3, 40                          # вопросов на компанию и новостей M3, из которых они берутся
FAILED = 5                                               # больше оборванных ответов – значит, сервер не работает
SAVED = report.RESULTS / "answers.json"
AMOUNT = re.compile(rf"{NUMBER.pattern}(?:\s?%|\s(?:тыс|млн|млрд|трлн|миллион|миллиард))")
DATE = re.compile(rf"\b\d{{1,2}} (?:{'|'.join(ask.MONTHS)})\b|\b20\d\d\b")
LATIN = re.compile(r"[A-Za-z]{3,}")
PROMPT = """По заголовку новости составь один вопрос, на который отвечает указанное в нем число. Кому задают вопрос, тот
заголовка не видел, поэтому повтори из заголовка, о чем речь: названия компаний, стран, городов и товаров, срок. Если
такие новости выходят каждый день, назови дату. Само число в вопросе не называй.

Примеры:
Дата: 3 марта. Заголовок: Индекс Dow Jones вырос на 1,1%. Ответ: 1,1%
{"question": "На сколько процентов вырос индекс Dow Jones 3 марта?"}
Дата: 9 мая. Заголовок: Toyota отзовет в Японии 200 тыс. машин из-за тормозов. Ответ: 200 тыс
{"question": "Сколько машин Toyota отзовет в Японии из-за тормозов?"}

Ответ – только JSON: {"question": ""}"""
REPHRASE = """Перепиши вопрос другими словами, смысл должен остаться прежним. Замени все слова, для которых есть замена.
Названия компаний, стран и городов и даты оставь. Ответ на вопрос не угадывай.

Примеры:
На сколько процентов вырос индекс Dow Jones 3 марта?
{"question": "Какую прибавку в процентах показал Dow Jones 3 марта?"}
Сколько машин Toyota отзовет в Японии из-за тормозов?
{"question": "Какое число автомобилей Toyota вернет на ремонт в Японии из-за неисправной тормозной системы?"}

Ответ – только JSON: {"question": ""}"""
SERVICE, WORDS = "как в сервисе", "только по словам вопроса"
WITH, WITHOUT = "новость с ответом есть", "новостей с этим числом нет"
RIGHT, OTHER, VAGUE, NOTHING = OUTCOMES = ("верное число", "другое число", "ответ без числа", "«ответа нет»")


def chosen(profiles, items, now) -> list[dict]:
    """До `EACH` новостей на компанию из первых `DEPTH` ее ленты M3: в заголовке одно число, и это доля или количество.
    Новость берется один раз, одно и то же число у компании тоже."""
    by_id, found = {item["id"]: item for item in items}, {}
    for key, company in profiles.items():
        fit = {}
        for item in (by_id[match.news_id] for match in rank(company, items, now, k=DEPTH)):
            if item["id"] not in found and len(NUMBER.findall(item["title"])) == 1 and AMOUNT.search(item["title"]):
                fit.setdefault(min(numbers(item["title"])), item)
        for value, item in list(fit.items())[:EACH]:
            found[item["id"]] = {"company": key, "news": item["id"], "title": item["title"], "value": value,
                                 "date": item["published_at"][:10]}
    return list(found.values())


def question(client, one: dict) -> str:
    """Вопрос о числе из заголовка. Пустая строка, если модель назвала само число, написала не вопрос или вставила
    английское слово, которого в заголовке нет."""
    _, month, day = map(int, one["date"].split("-"))
    user = (f"Дата: {day} {ask.MONTHS[month - 1]}. Заголовок: {one['title']}. "
            f"Ответ: {AMOUNT.search(one['title']).group()}")
    text = tidy(parse_json(client.chat([{"role": "system", "content": PROMPT}, {"role": "user", "content": user}]))
                .get("question"))
    foreign = {*LATIN.findall(text)} - {*LATIN.findall(one["title"])}
    return text if text.endswith("?") and not foreign and one["value"] not in numbers(DATE.sub("", text)) else ""


def rephrased(client, text: str) -> str:
    """Тот же вопрос другими словами или пустая строка, если модель вернула его без изменений или не вопрос."""
    other = tidy(parse_json(client.chat([{"role": "system", "content": REPHRASE}, {"role": "user", "content": text}]))
                 .get("question"))
    return other if other.endswith("?") and other != text else ""


def reply(client, company, items, now, text: str) -> dict:
    """Ответ сервиса на вопрос `text`: какие новости он отобрал и какие утверждения прошли проверку."""
    by_id = {item["id"]: item for item in items}
    news = [by_id[entry["id"]] for entry in feed.by_question(company, items, now, text)]
    return {"read": [item["id"] for item in news], **ask.answer(client, company, text, news)}


def outcome(points: list[dict], value: str, text: str) -> str:
    """Даты числом ответа не считаются, числа из самого вопроса тоже."""
    said = numbers(DATE.sub("", " ".join(point["text"] for point in points))) - numbers(DATE.sub("", text))
    return RIGHT if value in said else OTHER if said else VAGUE if points else NOTHING


def table(asked: list[dict]) -> str:
    chosen_news, asked = len(asked), [one for one in asked if one["question"] and WITHOUT in one]
    again = [one for one in asked if one.get("found")]
    lines = ["# Ответы на вопросы с известным ответом", "",
             f"Подходящих новостей {chosen_news}, вопросов по ним {len(asked)}, компаний "
             f"{len({one['company'] for one in asked})}, новости {SET}. Остальные пропущены: модель не составила "
             "годный вопрос или сервер оборвал ответ.", "", "Новость, по "
             f"которой составлен вопрос, сервис отобрал в {sum(one['news'] in one[WITH]['read'] for one in asked)} "
             f"случаях. Те же вопросы, переписанные другими словами ({len(again)}): " + ", ".join(
                 f"{name} – в {sum(one['news'] in one['found'][name] for one in again)}" for name in (SERVICE, WORDS))
             + ".", "",
             "| Новости | " + " | ".join(OUTCOMES) + " | доля желаемых ответов (95% интервал) |", "|---" * 6 + "|"]
    for name, wanted in ((WITH, RIGHT), (WITHOUT, NOTHING)):
        got = [outcome(one[name]["points"], one["value"], one["question"]) for one in asked]
        low, high = metrics.bootstrap_interval([result == wanted for result in got])
        lines.append(f"| {name} | " + " | ".join(str(got.count(result)) for result in OUTCOMES)
                     + f" | {got.count(wanted) / len(got):.0%} ({low:.0%}–{high:.0%}) |")
    for name, wanted in ((WITH, RIGHT), (WITHOUT, NOTHING)):
        lines += ["", f"## Остальные ответы: {name}", ""]
        for one in asked:
            result = outcome(one[name]["points"], one["value"], one["question"])
            if result != wanted:
                said = " ".join(point["text"] for point in one[name]["points"]) or "–"
                lines.append(f"- {one['question']} Ожидалось {one['value']}, {result}: {said}")
    return "\n".join([*lines, ""])


def run(asked: list[dict]) -> list[dict]:
    """Составляет вопросы и собирает ответы. Готовые ответы модели берутся из кэша."""
    items, _, end = load_set(report.SLICES / f"{SET}.json")
    profiles, settings = load_profiles(), get_settings()
    asked = asked or chosen(profiles, items, end)
    judge, client, failed = make_client(model=settings.judge_model), make_client(), []

    def write_question(one):
        one["question"] = question(judge, one)
        one["other"] = rephrased(judge, one["question"]) if one["question"] else ""

    def ask_both(one):
        company = profiles[one["company"]]
        others = [item for item in items if one["value"] not in numbers(news_text(item))]
        for name, news in ((WITH, items), (WITHOUT, others)):
            one[name] = reply(client, company, news, end, one["question"])
        if one["other"]:
            one["found"] = {SERVICE: [entry["id"] for entry in feed.by_question(company, items, end, one["other"])],
                            WORDS: [item["id"] for item, *_ in search(items, one["other"], any_word=ask.NEWS)]}

    def tried(step, one):
        """Сервер иногда обрывает ответ модели, такой вопрос пропускается."""
        try:
            step(one)
        except LLMUnavailable:
            failed.append(one)
            if len(failed) > FAILED:
                raise
    for one in asked:                                    # сначала все вопросы: две модели вместе в памяти не помещаются
        one["question"] = one["other"] = ""
        tried(write_question, one)
    for one in asked:
        if one["question"]:
            tried(ask_both, one)
    return asked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ask", action="store_true", help="составить вопросы и получить ответы сервиса")
    asked = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else []
    if parser.parse_args().ask:
        asked = run(asked)
        lines = [json.dumps(one, ensure_ascii=False) for one in asked]                  # вопрос – строка файла
        SAVED.write_text("[" + ",\n ".join(lines) + "]\n", encoding="utf-8")
    text = table(asked)
    (report.RESULTS / "answers.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
