"""Контрольный набор: дает ли модель те же ответы после смены весов, сервера или настроек и сколько на них уходит.

    uv run python -m backend.eval.control --save qwen2.5-14b      # запомнить ответы
    uv run python -m backend.eval.control --against qwen2.5-14b   # сравнить с запомненными

Тридцать проверок контекста и пятнадцать разборов влияния по пяти компаниям dev. Кэш не используется, запросы идут по
компаниям подряд, как в сервисе. Первый запрос загружает модель и в замер не входит. Сравниваются разобранные ответы, а
не текст. Граница записана заранее: ступень в среднем меняется не больше чем на `DRIFT`, через пороги показа переходит
не больше `CROSSED` новостей из тридцати, вид влияния (выигрыш, потери) сохраняется не меньше чем у `SAME` разборов из
пятнадцати. Ответы лежат в `results/control.json`.
"""

import argparse
import json
import random
import time

from backend.company.load import load_profiles
from backend.eval import report
from backend.eval.slice import load_set, weeks
from backend.llm.client import MODEL_OFF, CachedClient, make_client
from backend.match import context, impact
from backend.match.score import rank
from backend.service.feed import NOTICED

SAVED = report.RESULTS / "control.json"
COMPANIES, CONTEXTS, IMPACTS = 5, 6, 3                 # компаний и новостей на каждую
DRIFT, CROSSED, SAME = 0.05, 1, 13


def choose() -> list[tuple]:
    """[(компания, новости)]: случайные из первых ста новостей M3, набор всегда один и тот же."""
    items, start, end = load_set(report.SLICES / "dev.json")
    (_, now), = weeks(start, end)
    companies, by_id, pick = load_profiles(), {item["id"]: item for item in items}, random.Random("control")
    return [(companies[cid], [by_id[match.news_id] for match in pick.sample(
             rank(companies[cid], items, now, k=context.DEPTH), CONTEXTS)])
            for cid in sorted(pick.sample(sorted(companies), COMPANIES))]


def measure(client, chosen: list[tuple]) -> dict:
    """Ответы и время модели без кэша. `client` – сам клиент сервера, а не обертка с кэшем."""
    found = {"version": client.version(), "context": {}, "impact": {}, "seconds": {"context": [], "impact": []}}

    def timed(part, key, ask, company, item):
        started = time.perf_counter()
        found[part][key] = ask(client, company, item)
        found["seconds"][part].append(round(time.perf_counter() - started, 2))
    context.ask(client, *next((company, news[0]) for company, news in reversed(chosen)))
    for company, news in chosen:
        for item in news:
            timed("context", f"{company.id}|{item['id']}", context.ask, company, item)
    for company, news in chosen:
        for item in news[:IMPACTS]:
            timed("impact", f"{company.id}|{item['id']}", impact.ask, company, item)
    return found


def compare(new: dict, old: dict) -> tuple[bool, str]:
    """Укладывается ли разница в границы и строка с числами."""
    pairs = [(new["context"][key], old["context"][key]) for key in old["context"]]
    drift = sum(abs(a - b) for a, b in pairs) / len(pairs)
    crossed = sum(any((a >= edge) != (b >= edge) for edge in (context.ALIEN, NOTICED)) for a, b in pairs)
    same = sum(new["impact"][key]["kind"] == old["impact"][key]["kind"] for key in old["impact"])
    return (drift <= DRIFT and crossed <= CROSSED and same >= SAME,
            f"ступень отличается в среднем на {drift:.3f}, порог показа перешли {crossed} из {len(pairs)}, вид влияния "
            f"тот же у {same} из {len(old['impact'])}")


def speed(seconds: list[float]) -> str:
    ordered = sorted(seconds)
    return f"медиана {ordered[len(ordered) // 2]:.2f} с, 95% быстрее {ordered[int(len(ordered) * 0.95)]:.2f} с"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", help="под каким именем запомнить ответы")
    parser.add_argument("--against", help="с какими запомненными ответами сравнить")
    args = parser.parse_args()
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    client = make_client()
    if not isinstance(client, CachedClient):
        raise SystemExit(MODEL_OFF)
    found = measure(client.client, choose())
    print(f"{client.model}, {found['version']}")
    for part, name in (("context", "проверка контекста"), ("impact", "разбор влияния")):
        print(f"{name}: {speed(found['seconds'][part])}")
    if args.against:
        passed, text = compare(found, saved[args.against])
        print(f"{text}. {'В границах' if passed else 'Граница нарушена'}.")
    if args.save:
        SAVED.write_text(json.dumps(saved | {args.save: found}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
