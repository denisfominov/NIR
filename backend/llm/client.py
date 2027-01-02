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
import math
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

    def chat(self, messages: list[dict], options: str = "") -> str:
        raise LLMUnavailable(MODEL_OFF)

    choose = chat

    def known(self, messages: list[dict], options: str = "") -> None:
        return None


class HttpClient:
    """OpenAI-совместимый сервер. Ответ просится в виде JSON-объекта. С `tick` он приходит по частям, и после каждой
    части вызывается эта функция. Если она поднимет исключение, соединение закроется и сервер перестанет писать.
    `heard` получает уже написанную часть ответа."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 180.0, seed: int = 0,
                 transport: httpx.BaseTransport | None = None, max_tokens: int = 800, tick=None, heard=None):
        self.model = model
        self.heard = heard
        self.seed = seed
        self.max_tokens = max_tokens
        self.tick = tick
        self.found: str | None = None                  # см. version
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                 transport=transport)

    def version(self) -> str:
        """Отпечаток весов и версия сервера Ollama. У другого сервера их не узнать, тогда пустая строка."""
        if self.found is None:
            root = str(self.http.base_url).rstrip("/").removesuffix("/v1")
            try:
                models = self.http.get(f"{root}/api/tags", timeout=5).raise_for_status().json()["models"]
                digest = next(model["digest"] for model in models if model["name"] == self.model)
                server = self.http.get(f"{root}/api/version", timeout=5).raise_for_status().json()["version"]
                self.found = f"{digest[:12]}, ollama {server}"
            except (httpx.HTTPError, ValueError, KeyError, StopIteration):
                self.found = ""
        return self.found

    def _post(self, body: dict) -> dict:
        response = self.http.post("/chat/completions", json=body)
        response.raise_for_status()
        return response.json()["choices"][0]

    def _stream(self, body: dict) -> dict:
        text = ""
        with self.http.stream("POST", "/chat/completions", json=body | {"stream": True}) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                self.tick()
                part = json.loads(line.removeprefix("data: ")) if line.startswith("data: {") else {}
                if "error" in part:
                    raise LLMUnavailable(f"Сервер языковой модели оборвал ответ: {part['error']}")
                for choice in part.get("choices", []):
                    text += choice["delta"].get("content") or ""
                if self.heard and part:
                    self.heard(text)
        return {"message": {"content": text}}

    def _again(self, send, body: dict) -> dict:
        """Запрос с повтором, если с сервером нет соединения: он мог перезапускаться. Ошибки самой модели не
        повторяются, при температуре 0 ответ был бы тем же."""
        for pause in RETRY_AFTER:
            try:
                return send(body)
            except httpx.ConnectError:
                time.sleep(pause)
        return send(body)

    def chat(self, messages: list[dict]) -> str:
        # max_tokens обрывает зациклившийся ответ, обычный ответ в 2–3 раза короче
        return self._answer(messages, max_tokens=self.max_tokens,
                            response_format={"type": "json_object"})["message"]["content"]

    def choose(self, messages: list[dict], options: str) -> str:
        """Вероятности ответов одним знаком из `options`, JSON. Модель пишет один токен, поэтому отвечает в несколько
        раз быстрее. Если сервер не передает вероятности, весь вес у выбранного знака."""
        choice = self._answer(messages, max_tokens=1, logprobs=True, top_logprobs=20)
        found = dict.fromkeys(options, 0.0)
        tokens = ((choice.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs")
        for token in tokens or [{"token": choice["message"]["content"], "logprob": 0.0}]:
            sign = token["token"].strip()
            if sign in found:
                found[sign] += math.exp(token["logprob"])
        return json.dumps({sign: round(value, 4) for sign, value in found.items()})

    def _answer(self, messages: list[dict], **settings) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": self.seed, **settings}
        try:
            return self._again(self._stream if self.tick and body["max_tokens"] > 1 else self._post, body)
        except httpx.TimeoutException as error:
            raise LLMUnavailable(f"Языковая модель не ответила за {self.timeout / 60:.0f} мин. Возможно, она занята "
                                 "другим запросом, попробуйте позже.") from error
        except httpx.HTTPError as error:
            raise LLMUnavailable(f"Сервер языковой модели не отвечает: {error}") from error


class CachedClient:
    """Обертка с кэшем ответов. Ключ – модель и все сообщения, поэтому новая версия промпта не берет старый ответ."""

    def __init__(self, client, path: Path):
        self.client = client
        self.model = client.model
        self.conn = db.connect(path, db.CACHE)

    def key(self, messages: list[dict], options: str = "") -> str:
        asked = {"model": self.model, "messages": messages} | ({"options": options} if options else {})
        payload = json.dumps(asked, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def known(self, messages: list[dict], options: str = "") -> str | None:
        """Готовый ответ из кэша, без обращения к модели."""
        row = self.conn.execute("SELECT answer FROM answers WHERE key = ?", (self.key(messages, options),)).fetchone()
        return row[0] if row else None

    def chat(self, messages: list[dict]) -> str:
        return self._cached(messages, "", self.client.chat)

    def choose(self, messages: list[dict], options: str) -> str:
        return self._cached(messages, options, lambda messages: self.client.choose(messages, options))

    def _cached(self, messages: list[dict], options: str, ask) -> str:
        answer = self.known(messages, options)
        if answer is not None:
            return answer
        answer, version = ask(messages), getattr(self.client, "version", str)()
        # тот же вопрос мог прийти из другого запроса, пока модель отвечала: первый ответ остается. `with` закрывает
        # транзакцию и при ошибке, иначе открытая транзакция держит блокировку и другие процессы получают
        # «database is locked»
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO answers VALUES (?, ?, ?, ?, ?)",
                              (self.key(messages, options), self.model, answer,
                               datetime.now(timezone.utc).isoformat(timespec="seconds"), version))
        return answer


def make_client(settings=None, model: str = "", max_tokens: int = 800, timeout: float = 180.0, tick=None,
                heard=None):
    """Клиент по настройкам. С `off` методы на модели не запускаются, остальные работают как раньше. `model`
    заменяет модель из настроек (так создается судья для разметки), `tick` и `heard` описаны в `HttpClient`."""
    settings = settings or get_settings()
    if settings.llm_backend == "off":
        return OffClient()
    if settings.llm_backend != "openai":
        raise ValueError(f"неизвестный LLM_BACKEND={settings.llm_backend!r}, ожидается off или openai")
    client = HttpClient(settings.llm_base_url, model or settings.llm_model, settings.llm_api_key, timeout,
                        max_tokens=max_tokens, tick=tick, heard=heard)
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
