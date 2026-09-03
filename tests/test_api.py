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

    def fake_policy(fens, rating=None, variant=None, board_by_fen=None, oppo_rating=None):
        calls.append((fens, rating, variant, oppo_rating))
        return {
            fen: ({"e2e4": 1.0} if fen == START else {"e7e5": 1.0})
            for fen in fens
        }

    def fake_value(items, variant=None, board_by_fen=None):
        return {fen: (0.55, 40, 0.3) for fen, _self, _oppo in items}

    monkeypatch.setattr(api.inference, "move_probabilities_many", fake_policy)
    monkeypatch.setattr(api.inference, "value_evals_many", fake_value)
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
        ([START], 1200, "maia3-23m", None),
        ([AFTER_E4], 2200, "maia3-23m", None),
    ]
    assert result.model_dump()["positions"] == [
        {
            "fen": START,
            "probabilities": {"e2e4": 1.0},
            "score": 0.55,
            "cp": 40,
            "draw": 0.3,
        },
        {
            "fen": AFTER_E4,
            "probabilities": {"e7e5": 1.0},
            "score": 0.55,
            "cp": 40,
            "draw": 0.3,
        },
    ]


def test_policy_endpoint_batches_on_the_rating_pair(monkeypatch) -> None:
    """Same mover rating, different opponent -> two forward passes, not one.

    Maia conditions on the pair, so collapsing these onto one bucket would
    answer one of them with the other's distribution.
    """
    calls = []

    def fake_policy(fens, rating=None, variant=None, board_by_fen=None, oppo_rating=None):
        calls.append((fens, rating, oppo_rating))
        return {fen: {"e2e4": 1.0} for fen in fens}

    monkeypatch.setattr(api.inference, "move_probabilities_many", fake_policy)
    monkeypatch.setattr(
        api.inference, "value_evals_many", lambda items, variant=None, board_by_fen=None: {}
    )
    _endpoint(api.create_app(), "/v1/policies")(
        api.PolicyBatchRequest(
            variant="maia3-23m",
            positions=[
                api.PolicyPosition(fen=START, rating=1500, opponent_rating=1500),
                api.PolicyPosition(fen=START, rating=1500, opponent_rating=2400),
            ],
        ),
        Response(),
    )
    assert calls == [
        ([START], 1500, 1500),
        ([START], 1500, 2400),
    ]


def test_policy_endpoint_holds_decided_positions_out_of_the_value_call(monkeypatch) -> None:
    """An empty policy means the game is over; the value head does not apply there."""
    seen = []

    def fake_policy(fens, rating=None, variant=None, board_by_fen=None, oppo_rating=None):
        return {START: {"e2e4": 1.0}, AFTER_E4: {}}

    def fake_value(items, variant=None, board_by_fen=None):
        seen.extend(fen for fen, _self, _oppo in items)
        return {fen: (0.5, 0, 0.8) for fen, _self, _oppo in items}

    monkeypatch.setattr(api.inference, "move_probabilities_many", fake_policy)
    monkeypatch.setattr(api.inference, "value_evals_many", fake_value)
    result = _endpoint(api.create_app(), "/v1/policies")(
        api.PolicyBatchRequest(
            variant="maia3-23m",
            positions=[
                api.PolicyPosition(fen=START, rating=1500),
                api.PolicyPosition(fen=AFTER_E4, rating=1500),
            ],
        ),
        Response(),
    )
    assert seen == [START]
    decided = result.model_dump()["positions"][1]
    assert decided == {
        "fen": AFTER_E4,
        "probabilities": {},
        "score": None,
        "cp": None,
        "draw": None,
    }


def test_value_endpoint_returns_wire_contract(monkeypatch) -> None:
    def fake(items, variant):
        assert items == [(START, 1800, 2000)]
        assert variant == "maia3-5m"
        return {START: (0.625, 250, 0.2)}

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
        "positions": [{"fen": START, "score": 0.625, "cp": 250, "draw": 0.2}]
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
