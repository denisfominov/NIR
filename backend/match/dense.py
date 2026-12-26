"""M2 – векторный поиск: бейзлайн на языковой модели без профиля по признакам.

Описание компании и каждая новость переводятся в векторы одной моделью эмбеддингов, новости ранжируются по
косинусной близости к описанию. Модель – bge-m3 (Chen et al., 2024): она многоязычная и обучена в том числе на
русских текстах. Так проверяется, нужен ли структурированный профиль, или хватает смысловой близости текстов.

Эмбеддинги берутся с того же OpenAI-совместимого сервера, что и чат-модель (`/embeddings`), имя модели – в
настройке `EMBED_MODEL`. Пустое значение выключает M2. Векторы кэшируются в `llm_cache.db`.

    ollama pull bge-m3
"""

import hashlib
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from backend import db
from backend.company.schema import CompanyProfile
from backend.config import get_settings
from backend.llm.client import LLMUnavailable
from backend.match.tags import news_text

NEWS_CHARS = 1000
BATCH = 32


def profile_text(company: CompanyProfile) -> str:
    """Описание компании словами профиля: чем занимается, что покупает и продает, кому и где."""
    parts = [company.name, company.description]
    for title, group in (("Продукты", company.products), ("Сырье и затраты", company.inputs),
                         ("Рынки", company.markets), ("Покупатели", company.customers),
                         ("Поставщики", company.suppliers)):
        if group:
            parts.append(f"{title}: " + ", ".join(fact.value for fact in group))
    return ". ".join(part for part in parts if part)


class HttpEmbedder:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 120.0,
                 transport: httpx.BaseTransport | None = None):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                 transport=transport)

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        try:
            response = self.http.post("/embeddings", json={"model": self.model, "input": texts})
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise LLMUnavailable(f"сервер эмбеддингов не ответил: {error}") from error
        data = sorted(response.json()["data"], key=lambda row: row["index"])
        return [np.asarray(row["embedding"], dtype=np.float32) for row in data]


class CachedEmbedder:
    """Векторы по хэшу модели и текста: в памяти на время прогона и в SQLite между прогонами."""

    def __init__(self, embedder, path: Path):
        self.embedder = embedder
        self.model = embedder.model
        self.conn = db.connect(path, db.CACHE)
        self.memory: dict[str, np.ndarray] = {}

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()

    def known(self, texts: list[str]) -> list[np.ndarray | None]:
        """Готовые векторы, без обращения к модели. None – вектора еще нет."""
        keys = [self.key(text) for text in texts]
        missing = [key for key in dict.fromkeys(keys) if key not in self.memory]
        for start in range(0, len(missing), 500):
            chunk = missing[start:start + 500]
            rows = self.conn.execute(
                f"SELECT key, vector FROM embeddings WHERE key IN ({', '.join('?' * len(chunk))})", chunk)
            self.memory.update({key: np.frombuffer(blob, dtype=np.float32) for key, blob in rows})
        return [self.memory.get(key) for key in keys]

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        self.known(texts)
        keys = [self.key(text) for text in texts]
        todo = {key: text for key, text in zip(keys, texts) if key not in self.memory}
        pending = list(todo.items())
        for start in range(0, len(pending), BATCH):
            self.known([text for _, text in pending[start:start + BATCH]])      # вектор мог посчитать другой поток
            batch = [(key, text) for key, text in pending[start:start + BATCH] if key not in self.memory]
            if not batch:
                continue
            vectors = self.embedder.embed([text for _, text in batch])
            with self.conn:
                self.conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                                      [(key, self.model, vector.tobytes()) for (key, _), vector in zip(batch, vectors)])
            self.memory.update({key: vector for (key, _), vector in zip(batch, vectors)})
        return [self.memory[key] for key in keys]


def unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


class DenseRanker:
    """Метод с тем же входом и выходом, что у бейзлайнов."""

    def __init__(self, embedder):
        self.embedder = embedder

    def __call__(self, company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
        items = [item for item in items if item["published_at"] <= now.isoformat()]
        if not items:
            return []
        query = unit(self.embedder.embed([profile_text(company)])[0])
        vectors = self.embedder.embed([news_text(item)[:NEWS_CHARS] for item in items])
        scores = np.array([float(unit(vector) @ query) for vector in vectors])
        # при равной близости выше более свежая новость: сначала по времени, затем устойчиво по близости
        order = sorted(range(len(items)), key=lambda i: items[i]["published_at"], reverse=True)
        order = sorted(order, key=lambda i: -scores[i])
        return [items[i]["id"] for i in order[:k]]


def make_embedder(settings=None):
    """Эмбеддер по настройкам или None, если M2 выключен."""
    settings = settings or get_settings()
    if settings.llm_backend != "openai" or not settings.embed_model:
        return None
    return CachedEmbedder(HttpEmbedder(settings.llm_base_url, settings.embed_model, settings.llm_api_key),
                          settings.llm_cache_path)
