"""Пулинг новостей для разметки, файлы разметки и согласие разметчиков.

Пулинг (как в TREC): для каждой компании объединяются первые `depth` новостей всех методов, и размечается только
это объединение. Порядок перемешивается с фиксированным seed, чтобы разметчик не видел, какой метод что нашел.
Новость вне пула считается нерелевантной (оценка 0) для всех методов одинаково.

Файл разметки – `data/labels/<набор>/<компания>.csv` со столбцами `news_id`, `grade`, `note`. Пустая оценка – пара
еще не размечена.
"""

import csv
import hashlib
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

GRADES = (0, 1, 2, 3)
FIELDS = ("news_id", "grade", "note")


def pool(rankings: Mapping[str, Sequence[str]], depth: int = 10, seed: str = "") -> list[str]:
    """Объединение первых `depth` новостей каждого метода в перемешанном, но воспроизводимом порядке."""
    union = sorted({news_id for ranking in rankings.values() for news_id in ranking[:depth]})
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16))
    rng.shuffle(union)
    return union


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [{field: row.get(field) or "" for field in FIELDS} for row in csv.DictReader(file)]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)


def add_to_label_file(path: Path, news_ids: Sequence[str]) -> int:
    """Дописывает в файл новые новости без оценки, уже размеченные не трогает. Возвращает число добавленных."""
    rows = read_rows(path)
    known = {row["news_id"] for row in rows}
    new = [{"news_id": news_id, "grade": "", "note": ""} for news_id in news_ids if news_id not in known]
    write_rows(path, rows + new)
    return len(new)


def read_labels(path: Path) -> dict[str, int]:
    """Размеченные пары файла: {news_id: оценка}. Оценка вне 0–3 – ошибка."""
    labels = {}
    for row in read_rows(path):
        if row["grade"] == "":
            continue
        grade = int(row["grade"])
        if grade not in GRADES:
            raise ValueError(f"{path.name}: оценка {grade} для {row['news_id']} вне шкалы 0–3")
        labels[row["news_id"]] = grade
    return labels


def set_label(path: Path, news_id: str, grade: int, note: str = "") -> None:
    if grade not in GRADES:
        raise ValueError(f"оценка {grade} вне шкалы 0–3")
    rows = read_rows(path)
    for row in rows:
        if row["news_id"] == news_id:
            row["grade"], row["note"] = str(grade), note
            break
    else:
        raise KeyError(f"{news_id} нет в {path.name}")
    write_rows(path, rows)


def cohen_kappa(first: Sequence[int], second: Sequence[int], quadratic: bool = True) -> float:
    """Каппа Коэна для двух разметок одних пар. Квадратичные веса: расхождение 0 и 3 хуже, чем 2 и 3."""
    if len(first) != len(second) or not first:
        raise ValueError("нужны две непустые разметки одинаковой длины")
    size = len(GRADES)
    observed = np.zeros((size, size))
    for a, b in zip(first, second):
        observed[a, b] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    i, j = np.indices((size, size))
    weights = ((i - j) / (size - 1)) ** 2 if quadratic else (i != j).astype(float)
    disagreement = (weights * expected).sum()
    if disagreement == 0:
        return 1.0
    return float(1 - (weights * observed).sum() / disagreement)


def judge_and_human(folder: Path) -> list[tuple[str, str, int, int]]:
    """Пары, которые оценили и судья, и человек на выборке `<набор>-check`: компания, новость и обе оценки."""
    found = []
    for path in sorted(folder.with_name(f"{folder.name}-check").glob("*.csv")):
        judged = read_labels(folder / path.name)
        found += [(path.stem, news_id, judged[news_id], grade) for news_id, grade in read_labels(path).items()
                  if news_id in judged]
    return found
