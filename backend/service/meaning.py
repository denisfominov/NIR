"""Поиск по смыслу: новости о том же, о чем факты профиля, но другими словами.

M3 ищет в новостях слова и словосочетания профиля. В новости «Пятерочка» расширит ассортимент» ни одного слова из
профиля Магнита нет, хотя она о конкуренте. Поэтому каждый факт профиля целиком и начало каждой новости переводятся в
векторы (bge-m3, как в M2), и к первым новостям M3 добавляются `NEAR` самых близких хотя бы к одному факту. Близость еще
не значит, что новость важна, поэтому такие новости показываются только после проверки контекста.

Векторы считаются после сбора новостей и лежат в кэше. Новость, у которой вектора еще нет, по смыслу не ищется.
"""

import numpy as np

from backend.company.schema import FACT_GROUPS
from backend.llm.client import LLMUnavailable
from backend.match import dense
from backend.match.tags import news_text

NEAR = 30                  # сколько близких по смыслу новостей проверяет модель вдобавок к первым новостям M3
MEMORY: dict[str, np.ndarray] = {}                    # векторы, прочитанные из кэша: общие для всех запросов
MOST = 50_000              # векторов в памяти, 200 МБ: больше, чем новостей за две недели


def _embedder():
    embedder = dense.make_embedder()
    if embedder is not None:
        embedder.memory = MEMORY
    return embedder


def _text(item) -> str:
    return news_text(item)[:dense.NEWS_CHARS]


def prepare(items, step=lambda: None) -> int:
    """Считает недостающие векторы. `step` вызывается перед каждой партией: чтение заранее уступает расчетам
    пользователя. Возвращает число новых векторов."""
    global MEMORY
    if len(MEMORY) > MOST:                                # сервис работает неделями, старые новости больше не нужны
        MEMORY = {}                                       # начатые запросы дочитывают прежнюю память
    embedder = _embedder()
    if embedder is None:
        return 0
    texts = [_text(item) for item in items]
    todo = [text for text, vector in zip(texts, embedder.known(texts)) if vector is None]
    for start in range(0, len(todo), dense.BATCH):
        step()
        embedder.embed(todo[start:start + dense.BATCH])
    return len(todo)


def vectors(items) -> dict[str, np.ndarray]:
    """{новость: вектор ее начала}, приведенный к единичной длине. Только готовые, без запросов к модели."""
    embedder = _embedder()
    if embedder is None or not items:
        return {}
    return {item["id"]: dense.unit(vector) for item, vector in zip(items, embedder.known([_text(i) for i in items]))
            if vector is not None}


def closest(texts: list[str], items, count: int) -> dict[str, str]:
    """{новость: самый близкий к ней текст из `texts`}, от самой близкой новости."""
    embedder = _embedder()
    if embedder is None or not texts or not items:
        return {}
    found = [(item["id"], vector) for item, vector in zip(items, embedder.known([_text(item) for item in items]))
             if vector is not None]
    try:
        targets = np.stack([dense.unit(vector) for vector in embedder.embed(texts)])
    except LLMUnavailable:                                # этих векторов еще нет, а сервер моделей не отвечает
        return {}
    if not found:
        return {}
    vectors = np.stack([vector for _, vector in found])
    likeness = vectors @ targets.T / np.linalg.norm(vectors, axis=1, keepdims=True)
    order = np.argsort(-likeness.max(axis=1), kind="stable")[:count]
    return {found[row][0]: texts[likeness[row].argmax()] for row in order}


def near(company, items, skip: set[str]) -> dict[str, str]:
    """{новость: самый близкий к ней факт профиля}, от самой близкой, без новостей из `skip`."""
    facts = [fact.value for group in FACT_GROUPS for fact in getattr(company, group)]
    return closest(facts, [item for item in items if item["id"] not in skip], NEAR)
