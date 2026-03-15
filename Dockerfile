FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Копируем конфигурацию менеджера пакетов
COPY pyproject.toml uv.lock* ./

RUN uv sync --no-dev

FROM base AS test
# Устанавливаем ВСЕ зависимости (включая dev-группы: pytest, httpx)
RUN uv sync --dev
COPY main.py test_main.py ./
CMD ["uv", "run", "pytest", "-v"]

FROM base AS prod
# Передаем флаг --no-dev, чтобы в боевой образ не попадали линтеры и тесты
COPY main.py ./
EXPOSE 8080
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
