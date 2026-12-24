"""Клиент языковой модели: выключен или любой сервер с OpenAI-совместимым `/chat/completions`.

Такой протокол есть у локальных серверов (Ollama, llama.cpp, vLLM, LM Studio) и у облачных API, поэтому модель
меняется настройкой в `.env`, код остается тем же:

    LLM_BACKEND=openai
    LLM_BASE_URL=http://localhost:11434/v1
    LLM_MODEL=qwen2.5:14b-instruct

Ответы кэшируются в SQLite по хэшу модели и сообщений. Повторный прогон эксперимента не обращается к модели и дает
те же числа. Температура 0 и фиксированный seed уменьшают разброс, но не убирают его полностью, поэтому кэш – это
основной способ воспроизвести результат.
"""

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from backend.config import get_settings


class LLMUnavailable(RuntimeError):
    """Модель выключена в настройках или сервер не отвечает."""


# Изредка сервер обрывает ответ на одной новости (модель зацикливается). Такая новость пропускается, а несколько
# ошибок подряд значат, что сервер недоступен, и прогон останавливается.
MAX_ERRORS_IN_ROW = 3


class OffClient:
    model = "off"

    def chat(self, messages: list[dict]) -> str:
        raise LLMUnavailable("языковая модель выключена: LLM_BACKEND=off")


class HttpClient:
    """OpenAI-совместимый сервер. Ответ просится в виде JSON-объекта."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 180.0, seed: int = 0,
                 transport: httpx.BaseTransport | None = None, max_tokens: int = 800):
        self.model = model
        self.seed = seed
        self.max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                 transport=transport)

    def chat(self, messages: list[dict]) -> str:
        # max_tokens обрывает зациклившийся ответ, обычный ответ в 2–3 раза короче
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": self.seed,
                "max_tokens": self.max_tokens, "response_format": {"type": "json_object"}}
        try:
            response = self.http.post("/chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise LLMUnavailable(f"сервер модели не ответил: {error}") from error
        return response.json()["choices"][0]["message"]["content"]


LOCK_TIMEOUT = 60  # секунд ждать, пока кэш пишет другой процесс (сборщик, страница ленты, эксперимент)


class CachedClient:
    """Обертка с кэшем ответов. Ключ – модель и все сообщения, поэтому новая версия промпта не берет старый ответ."""

    def __init__(self, client, path: Path):
        self.client = client
        self.model = client.model
        self.conn = sqlite3.connect(path, timeout=LOCK_TIMEOUT)
        self.conn.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, model TEXT, answer TEXT, "
                          "created_at TEXT)")
        self.calls = 0
        self.hits = 0
        self.seconds = 0.0  # время запросов, которых не было в кэше

    def key(self, messages: list[dict]) -> str:
        payload = json.dumps({"model": self.model, "messages": messages}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def chat(self, messages: list[dict]) -> str:
        key = self.key(messages)
        row = self.conn.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        if row:
            self.hits += 1
            return row[0]
        started = time.perf_counter()
        answer = self.client.chat(messages)
        self.seconds += time.perf_counter() - started
        self.calls += 1
        # тот же вопрос мог прийти из другого запроса, пока модель отвечала: первый ответ остается. `with` закрывает
        # транзакцию и при ошибке, иначе открытая транзакция держит блокировку и другие процессы получают
        # «database is locked»
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO answers VALUES (?, ?, ?, ?)",
                              (key, self.model, answer, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return answer


def make_client(settings=None, model: str = "", max_tokens: int = 800):
    """Клиент по настройкам. С `off` методы на модели не запускаются, остальные работают как раньше. `model`
    заменяет модель из настроек (так создается судья для разметки)."""
    settings = settings or get_settings()
    if settings.llm_backend == "off":
        return OffClient()
    if settings.llm_backend != "openai":
        raise ValueError(f"неизвестный LLM_BACKEND={settings.llm_backend!r}, ожидается off или openai")
    client = HttpClient(settings.llm_base_url, model or settings.llm_model, settings.llm_api_key,
                        max_tokens=max_tokens)
    return CachedClient(client, settings.llm_cache_path)


def parse_json(answer: str) -> dict:
    """JSON-объект из ответа. Модели иногда оборачивают его в ```json ... ```, это снимается."""
    text = answer.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
