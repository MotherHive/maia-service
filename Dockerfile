FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /service
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MAIA_ENFORCE_SOURCE_URL=true

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

COPY maia_service ./maia_service
RUN uv sync --frozen --no-dev

EXPOSE 8010
CMD ["uv", "run", "uvicorn", "maia_service.api:app", "--host", "0.0.0.0", "--port", "8010", "--workers", "1"]
