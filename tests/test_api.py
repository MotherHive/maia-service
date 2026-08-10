from __future__ import annotations

import pytest
from fastapi import HTTPException, Response

from maia_service import api
from maia_service.config import settings

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def _endpoint(app, path: str):
    return next(route.endpoint for route in app.routes if route.path == path)


def test_policy_endpoint_preserves_order_and_batches_by_rating(monkeypatch) -> None:
    calls = []

    def fake(fens, rating, variant):
        calls.append((fens, rating, variant))
        return {
            fen: ({"e2e4": 1.0} if fen == START else {"e7e5": 1.0})
            for fen in fens
        }

    monkeypatch.setattr(api.inference, "move_probabilities_many", fake)
    response = Response()
    result = _endpoint(api.create_app(), "/v1/policies")(
        api.PolicyBatchRequest(
            variant="maia3-23m",
            positions=[
                api.PolicyPosition(fen=START, rating=1200),
                api.PolicyPosition(fen=AFTER_E4, rating=2200),
            ],
        ),
        response,
    )

    assert response.headers["x-maia-items"] == "2"
    assert response.headers["server-timing"].startswith("maia;dur=")
    assert calls == [
        ([START], 1200, "maia3-23m"),
        ([AFTER_E4], 2200, "maia3-23m"),
    ]
    assert result.model_dump()["positions"] == [
        {"fen": START, "probabilities": {"e2e4": 1.0}},
        {"fen": AFTER_E4, "probabilities": {"e7e5": 1.0}},
    ]


def test_value_endpoint_returns_wire_contract(monkeypatch) -> None:
    def fake(items, variant):
        assert items == [(START, 1800, 2000)]
        assert variant == "maia3-5m"
        return {START: (0.625, 250)}

    monkeypatch.setattr(api.inference, "value_evals_many", fake)
    result = _endpoint(api.create_app(), "/v1/values")(
        api.ValueBatchRequest(
            variant="maia3-5m",
            positions=[
                api.ValuePosition(
                    fen=START,
                    self_rating=1800,
                    opponent_rating=2000,
                )
            ],
        ),
        Response(),
    )
    assert result.model_dump() == {
        "positions": [{"fen": START, "score": 0.625, "cp": 250}]
    }


def test_service_token_is_enforced(monkeypatch) -> None:
    monkeypatch.setattr(settings, "maia_service_token", "secret")
    with pytest.raises(HTTPException) as denied:
        api._authorize(None)
    assert denied.value.status_code == 401


def test_source_endpoint_is_public_and_exact(monkeypatch) -> None:
    monkeypatch.setattr(settings, "maia_service_token", "secret")
    monkeypatch.setattr(settings, "maia_source_url", "https://example.test/repo/tree/abc")
    monkeypatch.setattr(settings, "maia_source_revision", "abc")
    response = Response()
    result = _endpoint(api.create_app(), "/source")(response)
    assert result == {
        "license": "AGPL-3.0-only",
        "source": "https://example.test/repo/tree/abc",
        "revision": "abc",
    }
    assert response.headers["link"] == (
        '<https://example.test/repo/tree/abc>; rel="source"'
    )


def test_missing_source_url_is_not_reported_as_compliant(monkeypatch) -> None:
    monkeypatch.setattr(settings, "maia_source_url", "")
    with pytest.raises(HTTPException) as denied:
        _endpoint(api.create_app(), "/source")(Response())
    assert denied.value.status_code == 503
