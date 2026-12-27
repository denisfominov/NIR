"""Верную ли сторону называет модель в разборе влияния, когда она известна заранее. Пишет `results/sides.md`.

    uv run python -m backend.eval.sides                 # нужна языковая модель, около 40 минут

Рассуждения модели никто не размечал. Но у новостей о курсе рубля, цене нефти и ключевой ставке сторона следует из
профиля: дешевый доллар выгоден поставщику импортных станков и невыгоден экспортеру удобрений, дорогая нефть помогает
Лукойлу и мешает Аэрофлоту, высокая ставка мешает застройщику, а Интер РАО получает больше процентов с остатка на
счетах. На таких парах видно, понимает ли модель, для кого событие хорошо, или повторяет один ответ для всех.

Верным считается ответ, где есть последствия только с ожидаемой стороны. В сервисе изменение курса рубля разбирает
правило (`backend/match/ruble.py`), а здесь на все новости отвечает модель. Нужна база с новостями обеих дат.
"""

from collections import Counter

from backend.company.load import load_profiles
from backend.eval import judge, report
from backend.llm.client import make_client
from backend.match import impact
from backend.news.store import connect

UP, DOWN = 1, -1
# {часть: {новость: что изменилось и куда}}
NEWS = {
    "15–17.12": {
        "1afb103d03ea183d": ("доллар", DOWN), "7932f5715b7566b8": ("доллар", UP), "30b92dcd981ad54b": ("доллар", UP),
        "8232015cb696c434": ("доллар", DOWN), "e645ab0b400fc532": ("доллар", DOWN),
        "0bdec6ceae40e3ed": ("доллар", DOWN), "fadc826b656b90b4": ("нефть", UP), "698549d6d0436bfa": ("нефть", DOWN),
        "9a542a2a52af9d29": ("нефть", DOWN), "6c3c4504ef3ec902": ("нефть", UP), "8c749eb2ef6a818e": ("нефть", UP),
        "d809039375a85e32": ("ставка", UP), "380aef64cd92eb1c": ("ставка", UP)},
    "24.12": {
        "cc2987a07697da7d": ("доллар", DOWN), "2c7bc7b2c7cda5b8": ("доллар", UP), "1c4ca5fe73e93cf1": ("доллар", DOWN),
        "f69eca35d34e33be": ("доллар", DOWN), "6df0c66fbb7cff16": ("доллар", DOWN),
        "2101de583484de86": ("доллар", DOWN), "89e6f13113bb2834": ("доллар", DOWN), "5324c62f5311efba": ("доллар", UP),
        "46d128c44134a09e": ("нефть", DOWN), "698c192fc27182a2": ("нефть", DOWN)}}
# что компании дает рост доллара, нефти и ставки: 1 – выигрыш, -1 – потери. Взято из тем профиля
GAINS = {"доллар": {"k2tool": -1, "nornickel": 1, "phosagro": 1, "polyus": 1},
         "нефть": {"aeroflot": -1, "lukoil": 1, "tatneft": 1},
         "ставка": {"interrao": 1, "k2tool": -1, "kamaz": -1, "lsr": -1, "pik": -1, "rushydro": -1, "sollers": -1}}
MARKS = ("верно", "обе стороны", "последствий нет", "наоборот")


def pairs(part: str) -> list[tuple[str, str, str, str]]:
    """(компания, новость, что изменилось, ожидаемый вид влияния)."""
    return [(company, news, what, "opportunity" if sign * way > 0 else "risk")
            for news, (what, way) in NEWS[part].items() for company, sign in GAINS[what].items()]


def mark(kind: str, right: str) -> str:
    return {right: "верно", "both": "обе стороны", "none": "последствий нет"}.get(kind, "наоборот")


def table(found: dict[tuple[str, str], Counter]) -> list[str]:
    lines = [f"| Новости | о чем | пар | {' | '.join(MARKS)} |", "|---" * (3 + len(MARKS)) + "|"]
    for part in NEWS:
        rows = {what: count for (key, what), count in found.items() if key == part}
        for what, count in [*rows.items(), ("все", sum(rows.values(), Counter()))]:
            lines.append(f"| {part} | {what} | {count.total()} | " + " | ".join(str(count[m]) for m in MARKS) + " |")
    return lines


def main() -> None:
    client, conn, companies, found = make_client(), connect(), load_profiles(), {}
    for part in NEWS:
        for company, news, what, right in pairs(part):
            item = judge.load_news(conn, news)
            if item is None:
                raise SystemExit(f"новости {news} нет в базе, нужны новости за {part}")
            answer = impact.ask(client, companies[company], item)
            found.setdefault((part, what), Counter())[mark(answer["kind"], right)] += 1
    text = ["# Разбор влияния: верную ли сторону называет модель", "",
            f"Промпт `{impact.PROMPT_VERSION}`, {client.model}. Ожидаемая сторона взята из тем профиля.", "",
            *table(found)]
    (report.RESULTS / "sides.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(table(found)))


if __name__ == "__main__":
    main()
