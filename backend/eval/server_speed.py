"""Какие настройки сервера модели ускоряют проверку контекста и разбор влияния. Пишет `results/server-speed.md`.

    uv run python -m backend.eval.server_speed --server путь/llama-server --model путь/модель.gguf

Каждый вариант запускается отдельным сервером llama.cpp на своем порту и отвечает на одни и те же вопросы контрольного
набора (`backend/eval/control.py`): тридцать проверок и пять разборов с шагами. Варианты идут по кругу `ROUNDS` раза,
чтобы нагрев и нехватка памяти не достались одному из них. Кэш ответов не используется. Другие программы с моделью на
время замера нужно закрыть. Ответы сравниваются с обычными настройками по границам контрольного набора.
"""

import argparse
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from backend.eval import control, report
from backend.llm.client import HttpClient
from backend.match import context, impact

PORT, ROUNDS, START = 8099, 2, 180
SAVED = report.RESULTS / "server-speed.json"
COMMON = ["-c", "4096", "-np", "1", "-b", "512", "-ub", "512", "--cache-ram", "0"]
GUESS = ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "16"]
# вариант: (настройки сервера, сколько проверок и сколько разборов идет одновременно)
VARIANTS = {
    "обычные настройки": (COMMON, 1, 1),
    "пакет 2048 токенов вместо 512": ([*COMMON, "-b", "2048", "-ub", "2048"], 1, 1),
    "угадывание слов по тексту запроса": ([*COMMON, *GUESS], 1, 1),
    "два запроса одновременно": ([*COMMON, "-np", "2", "-c", "8192", "--kv-unified"], 2, 2),
    "четыре запроса одновременно": ([*COMMON, "-np", "4", "-c", "8192", "--kv-unified"], 4, 2),
}


class Timed(HttpClient):
    """Клиент, который запоминает замеры сервера: чтение запроса, запись ответа, принятые догадки."""
    timings: list[dict] = []

    def _post(self, body: dict) -> dict:
        response = self.http.post("/chat/completions", json=body)
        response.raise_for_status()
        self.timings.append(response.json().get("timings") or {})
        return response.json()["choices"][0]

    def total(self, name: str) -> float:
        return sum(one.get(name) or 0 for one in self.timings)


def start(server: str, model: str, options: list[str]) -> subprocess.Popen:
    command = [server, "--model", model, "--port", str(PORT), "--host", "127.0.0.1", "--offline", "--no-jinja",
               "--chat-template", "chatml", "--flash-attn", "auto", "--no-webui", *options]
    running, since = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), time.monotonic()
    while time.monotonic() - since < START and running.poll() is None:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return running
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    running.terminate()
    raise SystemExit(f"Сервер не запустился: {' '.join(options)}")


def swapped() -> int:
    """Сколько страниц памяти система вернула с диска с момента запуска (macOS), иначе ноль."""
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        return int(next(line for line in text.splitlines() if "Swapins" in line).split()[-1].strip("."))
    except (OSError, StopIteration):
        return 0


def measure(chosen: list[tuple], checks: int, studies: int) -> dict:
    """Время обеих частей от первого вопроса до последнего ответа и сами ответы."""
    found, before = {}, swapped()
    pairs = {"context": [(company, item) for company, news in chosen for item in news],
             "impact": [(company, news[0]) for company, news in chosen]}
    client = Timed(f"http://127.0.0.1:{PORT}/v1", "local")
    client.timings = []
    context.ask(client, *pairs["context"][-1])            # первый запрос прогревает сервер и в замер не входит
    for part, ask, at_once in (("context", context.ask, checks), ("impact", impact.assess, studies)):
        client.timings, started = [], time.perf_counter()
        with ThreadPoolExecutor(at_once) as pool:
            answers = list(pool.map(lambda pair, ask=ask: ask(client, *pair), pairs[part]))
        found[part] = {f"{company.id}|{item['id']}": answer for (company, item), answer in zip(
            pairs[part], answers, strict=True)}
        found[f"{part}_seconds"] = time.perf_counter() - started
        found[f"{part}_server"] = {name: client.total(name) for name in (
            "prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "draft_n", "draft_n_accepted")}
    return found | {"swapins": swapped() - before}


def write(runs: dict[str, list[dict]]) -> str:
    base = next(iter(runs))
    usual = {part: statistics.mean(run[f"{part}_seconds"] for run in runs[base]) for part in ("context", "impact")}
    rows = []
    for name, found in runs.items():
        cells = []
        for part, size in (("context", len(found[0]["context"])), ("impact", len(found[0]["impact"]))):
            seconds = [run[f"{part}_seconds"] for run in found]
            cells += [f"{statistics.mean(seconds) / size:.2f} ({min(seconds) / size:.2f}–{max(seconds) / size:.2f})",
                      f"{usual[part] / statistics.mean(seconds):.2f}"]
        served = [run["impact_server"] for run in found]
        speed = sum(one["predicted_ms"] for one in served) / max(1, sum(one["predicted_n"] for one in served))
        guessed = sum(one["draft_n"] for one in served)
        hits = f"{sum(one['draft_n_accepted'] for one in served) / guessed:.0%}" if guessed else "–"
        first, own = runs[base][0], found[0]
        moved = max(abs(own["context"][key] - value) for key, value in first["context"].items())
        kinds = sum(own["impact"][key]["kind"] == value["kind"] for key, value in first["impact"].items())
        swaps = sum(run["swapins"] for run in found)
        rows.append(f"| {name} | {' | '.join(cells)} | {speed:.0f} | {hits} | {moved:.2f} | {kinds} из "
                    f"{len(first['impact'])} | {swaps} |")
    text = "\n".join([
        "# Настройки сервера модели", "",
        f"Кругов: {len(runs[base])}. В скобках самый быстрый и самый медленный круг. Ускорение – во сколько раз "
        "быстрее обычных настроек.", "",
        "| Вариант | проверка, с на новость | ускорение | разбор с шагами, с | ускорение | мс на токен ответа | "
        "принято догадок | наибольший сдвиг балла проверки | вид влияния тот же | страниц с диска |",
        "|---" * 10 + "|", *rows, ""])
    (report.RESULTS / "server-speed.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", required=True, help="программа llama-server, у Ollama лежит в папке lib/ollama")
    parser.add_argument("--model", required=True, help="файл весов gguf")
    args = parser.parse_args()
    chosen, runs = control.choose(), {name: [] for name in VARIANTS}
    for number in range(ROUNDS):
        for name, (options, checks, studies) in VARIANTS.items():
            server = start(args.server, args.model, options)
            try:
                runs[name].append(measure(chosen, checks, studies))
            finally:
                server.terminate()
                server.wait()
            last = runs[name][-1]
            print(number + 1, name, round(last["context_seconds"], 1), round(last["impact_seconds"], 1),
                  last["swapins"], flush=True)
            SAVED.write_text(json.dumps(runs, ensure_ascii=False) + "\n", encoding="utf-8")
    print(write(runs))


if __name__ == "__main__":
    main()
