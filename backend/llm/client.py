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
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from backend import db
from backend.config import get_settings


class LLMUnavailable(RuntimeError):
    """Модель выключена в настройках или сервер не отвечает. Текст ошибки показывается пользователю."""


MODEL_OFF = "Языковая модель выключена в настройках сервиса (LLM_BACKEND=off)."


# Изредка сервер обрывает ответ на одной новости (модель зацикливается). Такая новость пропускается, а несколько
# ошибок подряд значат, что сервер недоступен, и прогон останавливается.
MAX_ERRORS_IN_ROW = 3
RETRY_AFTER = (1, 3)   # секунд между повторами, если соединения нет


class OffClient:
    model = "off"

    def chat(self, messages: list[dict]) -> str:
        raise LLMUnavailable(MODEL_OFF)


class HttpClient:
    """OpenAI-совместимый сервер. Ответ просится в виде JSON-объекта."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 180.0, seed: int = 0,
                 transport: httpx.BaseTransport | None = None, max_tokens: int = 800):
        self.model = model
        self.seed = seed
        self.max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                 transport=transport)

    def _post(self, body: dict) -> httpx.Response:
        """Запрос с повтором, если с сервером нет соединения: он мог перезапускаться. Ошибки самой модели не
        повторяются, при температуре 0 ответ был бы тем же."""
        for pause in RETRY_AFTER:
            try:
                return self.http.post("/chat/completions", json=body)
            except httpx.ConnectError:
                time.sleep(pause)
        return self.http.post("/chat/completions", json=body)

    def chat(self, messages: list[dict]) -> str:
        # max_tokens обрывает зациклившийся ответ, обычный ответ в 2–3 раза короче
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": self.seed,
                "max_tokens": self.max_tokens, "response_format": {"type": "json_object"}}
        try:
            response = self._post(body)
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise LLMUnavailable(f"Языковая модель не ответила за {self.timeout / 60:.0f} мин. Возможно, она занята "
                                 "другим запросом, попробуйте позже.") from error
        except httpx.HTTPError as error:
            raise LLMUnavailable(f"Сервер языковой модели не отвечает: {error}") from error
        return response.json()["choices"][0]["message"]["content"]


class CachedClient:
    """Обертка с кэшем ответов. Ключ – модель и все сообщения, поэтому новая версия промпта не берет старый ответ."""

    def __init__(self, client, path: Path):
        self.client = client
        self.model = client.model
        self.conn = db.connect(path, db.CACHE)

    def key(self, messages: list[dict]) -> str:
        payload = json.dumps({"model": self.model, "messages": messages}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def chat(self, messages: list[dict]) -> str:
        key = self.key(messages)
        row = self.conn.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        if row:
            return row[0]
        answer = self.client.chat(messages)
        # тот же вопрос мог прийти из другого запроса, пока модель отвечала: первый ответ остается. `with` закрывает
        # транзакцию и при ошибке, иначе открытая транзакция держит блокировку и другие процессы получают
        # «database is locked»
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO answers VALUES (?, ?, ?, ?)",
                              (key, self.model, answer, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return answer


def make_client(settings=None, model: str = "", max_tokens: int = 800, timeout: float = 180.0):
    """Клиент по настройкам. С `off` методы на модели не запускаются, остальные работают как раньше. `model`
    заменяет модель из настроек (так создается судья для разметки)."""
    settings = settings or get_settings()
    if settings.llm_backend == "off":
        return OffClient()
    if settings.llm_backend != "openai":
        raise ValueError(f"неизвестный LLM_BACKEND={settings.llm_backend!r}, ожидается off или openai")
    client = HttpClient(settings.llm_base_url, model or settings.llm_model, settings.llm_api_key, timeout,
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
