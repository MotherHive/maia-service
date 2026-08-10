# Maia Inference Service

An independently buildable network service for Maia 3 policy and value
inference. This repository is licensed under AGPL-3.0-only because it imports
and adapts the AGPL-licensed `maia3` package.

It deliberately contains no product analysis, accounts, billing, game session,
or frontend code. The private product backend communicates with it only through
the documented JSON/HTTP API.

## Run locally

```bash
uv sync --frozen
cp .env.example .env
# For local-only testing, set MAIA_ENFORCE_SOURCE_URL=false until published.
uv run uvicorn maia_service.api:app --host 127.0.0.1 --port 8010 --workers 1
```

Use exactly one worker per GPU. The process owns one model cache and a
cross-request inference batcher; additional Uvicorn workers duplicate model
memory and prevent batching across those workers.

To repeat the direct-versus-HTTP parity and latency measurement with the service
running:

```bash
PERSIST_CACHE=false uv run python scripts/benchmark_transport.py \
  --batch-sizes 1,16,64,256 --repetitions 3
```

## API

- `GET /health`
- `GET /source` — AGPL license, exact public source URL, and deployed revision
- `POST /v1/warmup`
- `POST /v1/policies`
- `POST /v1/values`

Inference endpoints accept `Authorization: Bearer <MAIA_SERVICE_TOKEN>` when a
token is configured. Put the service on a private network as well; the token is
defense in depth, not a substitute for network isolation.

Policy request:

```json
{
  "variant": "maia3-23m",
  "positions": [{"fen": "...", "rating": 1800}]
}
```

Value request:

```json
{
  "variant": "maia3-23m",
  "positions": [
    {"fen": "...", "self_rating": 1800, "opponent_rating": 2000}
  ]
}
```

## Production/source compliance

Before serving production traffic:

1. Publish this complete repository under AGPL-3.0-only.
2. Build from a committed revision and retain the matching lockfile.
3. Set `MAIA_SOURCE_URL` to the public URL for that exact tag or commit.
4. Set `MAIA_SOURCE_REVISION` to the deployed commit and
   `MAIA_ENFORCE_SOURCE_URL=true`.
5. Keep `/source` reachable without bearer authentication and expose the same
   source link in the user-facing product's open-source notices.
6. Publish modifications whenever the deployed service changes.

The pinned Maia3 revision is declared in `pyproject.toml`; its source is
available from [CSSLab/maia3](https://github.com/CSSLab/maia3).

This checklist is an engineering aid, not legal advice.
