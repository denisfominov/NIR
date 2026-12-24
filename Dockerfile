FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

# зависимости отдельным слоем: он пересобирается, только когда меняется uv.lock
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

COPY . .

# сервис работает без прав администратора, базы лежат в томе /storage
RUN useradd --create-home app && mkdir /storage && chown app /storage
USER app
ENV NEWS_DB_PATH=/storage/news.db LLM_CACHE_PATH=/storage/llm_cache.db
VOLUME /storage
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
