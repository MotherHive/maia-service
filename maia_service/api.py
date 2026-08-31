"""HTTP API for the independently deployed Maia inference service."""

from __future__ import annotations

from contextlib import asynccontextmanager
import secrets
from time import perf_counter

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field

from maia_service import __version__, inference
from maia_service.config import settings

MAX_BATCH_POSITIONS = 4096


class PolicyPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fen: str
    rating: int = Field(ge=0, le=4000)
    # Maia conditions on both players' ratings, for the policy head as well as
    # the value head. Optional so a caller with no opponent in mind (a single
    # position lookup, a research sweep) keeps the old meaning: opponent equals
    # self.
    opponent_rating: int | None = Field(default=None, ge=0, le=4000)


class PolicyBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant: str
    positions: list[PolicyPosition] = Field(
        ..., min_length=1, max_length=MAX_BATCH_POSITIONS
    )


class PolicyPositionResult(BaseModel):
    fen: str
    probabilities: dict[str, float]
    # The value head from the same forward pass, White POV. Null for a decided
    # position, where the value head does not apply and the caller supplies the
    # verdict instead.
    score: float | None = None
    cp: int | None = None
    # Draw mass from the same WDL softmax, side-independent. Carried because
    # score and cp are the same axis (cp == (2*score - 1) * 1000), so the pair
    # cannot distinguish "either side might win" from "nobody wins this" -- both
    # sit at score 0.5. With draw, the full W/D/L is recoverable downstream:
    # win = score - draw/2, loss = 1 - score - draw/2.
    draw: float | None = None


class PolicyBatchResponse(BaseModel):
    positions: list[PolicyPositionResult]


class ValuePosition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fen: str
    self_rating: int = Field(ge=0, le=4000)
    opponent_rating: int = Field(ge=0, le=4000)


class ValueBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant: str
    positions: list[ValuePosition] = Field(
        ..., min_length=1, max_length=MAX_BATCH_POSITIONS
    )


class ValuePositionResult(BaseModel):
    fen: str
    score: float
    cp: int
    # See PolicyPositionResult.draw.
    draw: float | None = None


class ValueBatchResponse(BaseModel):
    positions: list[ValuePositionResult]


def _authorize(authorization: str | None = Header(default=None)) -> None:
    token = settings.maia_service_token
    expected = f"Bearer {token}"
    if token and (
        authorization is None or not secrets.compare_digest(authorization, expected)
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")


def _source_headers(response: Response) -> None:
    if settings.maia_source_url:
        response.headers["Link"] = f'<{settings.maia_source_url}>; rel="source"'
    response.headers["X-Source-Revision"] = settings.maia_source_revision


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.maia_enforce_source_url and not settings.maia_source_url:
        raise RuntimeError(
            "MAIA_SOURCE_URL must identify the exact public Corresponding Source"
        )
    if settings.maia_warmup_on_startup:
        inference.warmup()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="Maia Inference Service",
        version=__version__,
        lifespan=lifespan,
        license_info={
            "name": "GNU Affero General Public License v3.0",
            "identifier": "AGPL-3.0-only",
        },
    )

    @application.get("/health")
    def health(response: Response) -> dict[str, str]:
        _source_headers(response)
        return {"status": "ok", "version": __version__}

    @application.get("/source")
    def source(response: Response) -> dict[str, str]:
        if not settings.maia_source_url:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Corresponding Source URL is not configured",
            )
        _source_headers(response)
        return {
            "license": "AGPL-3.0-only",
            "source": settings.maia_source_url,
            "revision": settings.maia_source_revision,
        }

    @application.post("/v1/warmup", dependencies=[Depends(_authorize)])
    def warmup(response: Response) -> dict[str, str]:
        started = perf_counter()
        inference.warmup()
        response.headers["Server-Timing"] = (
            f"maia;dur={(perf_counter() - started) * 1000.0:.3f}"
        )
        _source_headers(response)
        return {"status": "ready"}

    @application.post(
        "/v1/policies",
        response_model=PolicyBatchResponse,
        dependencies=[Depends(_authorize)],
    )
    def policies(request: PolicyBatchRequest, response: Response) -> PolicyBatchResponse:
        started = perf_counter()
        # Bucket on the rating pair, not the mover's rating alone: each pair is
        # a different conditioning and so a different forward pass.
        buckets: dict[tuple[int, int | None], list[str]] = {}
        for position in request.positions:
            buckets.setdefault(
                (position.rating, position.opponent_rating), []
            ).append(position.fen)
        results: dict[str, dict[str, float]] = {}
        values: dict[str, tuple[float, int, float]] = {}
        for (rating, oppo_rating), fens in buckets.items():
            policies, evals = inference.policy_and_value_many(
                fens, rating, request.variant, oppo_rating=oppo_rating
            )
            results.update(policies)
            values.update(evals)
        response.headers["Server-Timing"] = (
            f"maia;dur={(perf_counter() - started) * 1000.0:.3f}"
        )
        response.headers["X-Maia-Items"] = str(len(request.positions))
        _source_headers(response)
        return PolicyBatchResponse(
            positions=[
                PolicyPositionResult(
                    fen=position.fen,
                    probabilities=results.get(position.fen, {}),
                    score=values.get(position.fen, (None, None, None))[0],
                    cp=values.get(position.fen, (None, None, None))[1],
                    draw=values.get(position.fen, (None, None, None))[2],
                )
                for position in request.positions
            ]
        )

    @application.post(
        "/v1/values",
        response_model=ValueBatchResponse,
        dependencies=[Depends(_authorize)],
    )
    def values(request: ValueBatchRequest, response: Response) -> ValueBatchResponse:
        started = perf_counter()
        items = [
            (position.fen, position.self_rating, position.opponent_rating)
            for position in request.positions
        ]
        results = inference.value_evals_many(items, request.variant)
        response.headers["Server-Timing"] = (
            f"maia;dur={(perf_counter() - started) * 1000.0:.3f}"
        )
        response.headers["X-Maia-Items"] = str(len(request.positions))
        _source_headers(response)
        return ValueBatchResponse(
            positions=[
                ValuePositionResult(
                    fen=position.fen,
                    score=results.get(position.fen, (0.5, 0, 1.0))[0],
                    cp=results.get(position.fen, (0.5, 0, 1.0))[1],
                    draw=results.get(position.fen, (0.5, 0, 1.0))[2],
                )
                for position in request.positions
            ]
        )

    return application


app = create_app()
