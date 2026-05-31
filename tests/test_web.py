"""Tests for the FastAPI web backend (DEPLOY.md §2/§3).

Every test drives the app through :class:`fastapi.testclient.TestClient` built from
``create_app(settings=...)`` so the production wiring (routes, error handlers, SPA
mount) is exercised end to end. No network, AWS, or Bedrock is ever touched:

* ``/api/decompose`` monkeypatches the ``decompose`` node bound into the api module
  with a fake coroutine returning a contract-valid :class:`IdeaDecomposition`
  (mirroring a Bedrock tool-call result, ``driver_keywords`` included).
* ``/api/run`` monkeypatches the ``run_pipeline`` symbol bound into the api module
  with a fake coroutine returning a :class:`CompassState` carrying ``report_json``.

Settings are always built with ``_env_file=None`` so the developer's real ``.env``
never leaks into the test run, and an explicit provider / demand source is pinned so
``/api/health`` assertions are deterministic.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from demand_compass.config import Settings
from demand_compass.contracts import (
    CategoryPrimitive,
    CompassState,
    IdeaDecomposition,
    make_idea_id,
)
from demand_compass.exceptions import (
    BudgetExceededError,
    ConfigError,
    DemandSourceError,
)
from demand_compass.web import api as web_api
from demand_compass.web.api import create_app

# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def settings() -> Settings:
    """Deterministic settings with ``_env_file=None`` (no real ``.env`` leakage)."""
    return Settings(
        _env_file=None,
        decompose_provider="bedrock",
        demand_source="dataforseo",
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    """A ``TestClient`` over an app built from injected ``settings``."""
    return TestClient(create_app(settings=settings))


def _fake_decomposition(idea: str) -> IdeaDecomposition:
    """A contract-valid decomposition (weights normalized to ~1 by the contract)."""
    return IdeaDecomposition(
        idea_id=make_idea_id(idea),
        raw_text=idea,
        primitives=[
            CategoryPrimitive(
                id="ai_journaling",
                label="AI journaling",
                weight=0.6,
                seed_keywords=["ai journal", "journaling app", "mood diary"],
                driver_keywords=["mental health", "self-reflection", "wellness industry"],
                sybilion_driver_categories=[9, 10],
            ),
            CategoryPrimitive(
                id="wellness",
                label="Wellness tracking",
                weight=0.4,
                seed_keywords=["wellness app", "habit tracker", "meditation"],
                driver_keywords=["consumer wellness", "health spending"],
                sybilion_driver_categories=[9],
            ),
        ],
    )


# --------------------------------------------------------------------------- #
# GET /api/health                                                             #
# --------------------------------------------------------------------------- #


def test_health_returns_ok_with_provider_and_demand_source(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    # Reflects the injected settings, not the developer's real .env.
    assert body["decompose_provider"] == "bedrock"
    assert body["demand_source"] == "dataforseo"


def test_health_reflects_injected_settings() -> None:
    other = Settings(
        _env_file=None, decompose_provider="anthropic", demand_source="google_trends"
    )
    with TestClient(create_app(settings=other)) as c:
        body = c.get("/api/health").json()
    assert body["decompose_provider"] == "anthropic"
    assert body["demand_source"] == "google_trends"


# --------------------------------------------------------------------------- #
# GET /api/catalog                                                            #
# --------------------------------------------------------------------------- #


def test_catalog_returns_markets_and_categories(client: TestClient) -> None:
    resp = client.get("/api/catalog")
    assert resp.status_code == 200
    body = resp.json()

    assert "markets" in body
    assert "driver_categories" in body
    assert len(body["markets"]) >= 1
    assert len(body["driver_categories"]) >= 1

    # Markets carry iso / label / region_code (no network).
    isos = {m["iso"] for m in body["markets"]}
    assert "DE" in isos and "US" in isos
    de = next(m for m in body["markets"] if m["iso"] == "DE")
    assert de["label"] == "Germany"
    assert de["region_code"] == 276

    # Driver categories are {code, name} pairs sorted ascending by code.
    codes = [c["code"] for c in body["driver_categories"]]
    assert codes == sorted(codes)
    assert any(c["name"] == "Health" for c in body["driver_categories"])


# --------------------------------------------------------------------------- #
# GET /api/report/demo                                                        #
# --------------------------------------------------------------------------- #


def test_demo_report_returns_bundled_report_with_markets(client: TestClient) -> None:
    resp = client.get("/api/report/demo")
    assert resp.status_code == 200
    body = resp.json()

    # The bundled real prior report is returned verbatim.
    assert "markets" in body
    assert isinstance(body["markets"], list) and len(body["markets"]) >= 1
    first = body["markets"][0]
    assert "market" in first
    assert "verdict" in first
    assert "composite_score" in first
    assert "p50_trajectory" in first
    # Carries the full forecast fan: input history line + 80% (p10/p90) and 90%
    # (p05/p95) bands, on every market.
    for m in body["markets"]:
        assert m["history"], f"{m['market']} demo missing history"
        assert m["p05_band"], f"{m['market']} demo missing p05 band"
        assert m["p95_band"], f"{m['market']} demo missing p95 band"
        # History (0-1) precedes the forecast horizon (history flows into the fan).
        assert all(0.0 <= v <= 1.0 for v in m["history"].values())
        last_hist = list(m["history"].keys())[-1]
        first_fc = list(m["p50_trajectory"].keys())[0]
        assert last_hist < first_fc
        # 90% band brackets the 80% band at each forecast month.
        for month, mid in m["p50_trajectory"].items():
            assert m["p05_band"][month] <= m["p10_band"][month] <= mid
            assert mid <= m["p90_band"][month] <= m["p95_band"][month]
    # Carries the v1 demand-only limitation banner.
    assert "limitation" in body


# --------------------------------------------------------------------------- #
# POST /api/decompose  (fake bedrock decompose, no AWS)                        #
# --------------------------------------------------------------------------- #


def test_decompose_returns_primitives_with_driver_keywords(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def fake_decompose(state: Any, *, settings: Settings, **_: Any) -> dict[str, Any]:
        # The route never injects a client, so the node would build its own Bedrock
        # client from settings — we replace the whole node to keep it offline.
        captured["raw_text"] = state.raw_text
        captured["provider"] = settings.decompose_provider
        return {
            "idea_id": state.idea_id,
            "decomposition": _fake_decomposition(state.raw_text),
        }

    monkeypatch.setattr(web_api, "decompose", fake_decompose)

    with TestClient(create_app(settings=settings)) as c:
        resp = c.post("/api/decompose", json={"idea": "an AI journaling app"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["idea_id"].startswith("idea_")
    assert len(body["primitives"]) == 2

    p0 = body["primitives"][0]
    assert p0["id"] == "ai_journaling"
    assert p0["label"] == "AI journaling"
    # driver_keywords present and distinct from seed_keywords (DEPLOY.md §2).
    assert p0["driver_keywords"] == ["mental health", "self-reflection", "wellness industry"]
    assert p0["seed_keywords"] == ["ai journal", "journaling app", "mood diary"]
    assert p0["sybilion_driver_categories"] == [9, 10]
    assert "weight" in p0

    # The node saw the request idea under the deploy's (bedrock) provider.
    assert captured["raw_text"] == "an AI journaling app"
    assert captured["provider"] == "bedrock"


def test_decompose_rejects_blank_idea(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # min_length=1 on the request model -> a whitespace-only idea is non-empty for
    # pydantic but the route strips and rejects it with 400.
    async def fake_decompose(*_: Any, **__: Any) -> dict[str, Any]:  # pragma: no cover
        raise AssertionError("decompose must not run on a blank idea")

    monkeypatch.setattr(web_api, "decompose", fake_decompose)
    with TestClient(create_app(settings=settings)) as c:
        resp = c.post("/api/decompose", json={"idea": "   "})
    assert resp.status_code == 400


def test_decompose_missing_idea_is_422(client: TestClient) -> None:
    resp = client.post("/api/decompose", json={})
    assert resp.status_code == 422


def test_decompose_provider_failure_becomes_422(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_: Any, **__: Any) -> dict[str, Any]:
        raise RuntimeError("bedrock exploded")

    monkeypatch.setattr(web_api, "decompose", boom)
    with TestClient(create_app(settings=settings)) as c:
        resp = c.post("/api/decompose", json={"idea": "anything"})
    assert resp.status_code == 422
    assert "decompose failed" in resp.json()["detail"]


def test_decompose_config_error_maps_to_400(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_: Any, **__: Any) -> dict[str, Any]:
        raise ConfigError("misconfigured")

    monkeypatch.setattr(web_api, "decompose", boom)
    with TestClient(
        create_app(settings=settings), raise_server_exceptions=False
    ) as c:
        resp = c.post("/api/decompose", json={"idea": "anything"})
    assert resp.status_code == 400
    assert resp.json()["error"] == "config_error"


# --------------------------------------------------------------------------- #
# POST /api/run  (monkeypatched run_pipeline, no network)                      #
# --------------------------------------------------------------------------- #


def test_run_returns_report_json(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_pipeline(raw_text: str, *, settings: Settings, **_: Any) -> CompassState:
        captured["raw_text"] = raw_text
        captured["demand_source"] = settings.demand_source
        return CompassState(
            idea_id=make_idea_id(raw_text),
            raw_text=raw_text,
            report_json={"markets": [{"market": "DE", "verdict": "wait"}], "flags": []},
            flags=["v1 demand-only: supply stubbed at neutral 0.5"],
        )

    monkeypatch.setattr(web_api, "run_pipeline", fake_run_pipeline)

    with TestClient(create_app(settings=settings)) as c:
        resp = c.post("/api/run", json={"idea": "a habit tracking app"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["report_json"]["markets"][0]["market"] == "DE"
    assert body["idea_id"].startswith("idea_")
    assert body["dropped_series"] == 0
    assert "v1 demand-only: supply stubbed at neutral 0.5" in body["flags"]

    assert captured["raw_text"] == "a habit tracking app"
    # No demand_source override in the body -> the settings' demand source is used.
    assert captured["demand_source"] == "dataforseo"


def test_run_applies_demand_source_override(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_pipeline(raw_text: str, *, settings: Settings, **_: Any) -> CompassState:
        captured["demand_source"] = settings.demand_source
        return CompassState(idea_id=make_idea_id(raw_text), raw_text=raw_text, report_json={})

    monkeypatch.setattr(web_api, "run_pipeline", fake_run_pipeline)

    with TestClient(create_app(settings=settings)) as c:
        resp = c.post(
            "/api/run", json={"idea": "x", "demand_source": "google_trends"}
        )

    assert resp.status_code == 200
    assert captured["demand_source"] == "google_trends"


def test_run_budget_exceeded_maps_to_402(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_: Any, **__: Any) -> CompassState:
        raise BudgetExceededError(estimated_credits=30000, ceiling=24000, n_jobs=30)

    monkeypatch.setattr(web_api, "run_pipeline", boom)
    with TestClient(
        create_app(settings=settings), raise_server_exceptions=False
    ) as c:
        resp = c.post("/api/run", json={"idea": "x"})
    assert resp.status_code == 402
    body = resp.json()
    assert body["error"] == "budget_exceeded"
    assert body["estimated_credits"] == 30000


def test_run_demand_source_error_maps_to_502(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_: Any, **__: Any) -> CompassState:
        raise DemandSourceError("dataforseo 500")

    monkeypatch.setattr(web_api, "run_pipeline", boom)
    with TestClient(
        create_app(settings=settings), raise_server_exceptions=False
    ) as c:
        resp = c.post("/api/run", json={"idea": "x"})
    assert resp.status_code == 502
    assert resp.json()["error"] == "demand_source_error"


# --------------------------------------------------------------------------- #
# GET /  — SPA mount serves index.html                                        #
# --------------------------------------------------------------------------- #


def test_root_serves_spa_index_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    # The bundled SPA shell (DEPLOY.md §4) mentions the app name.
    assert "Demand Compass" in resp.text


def test_api_routes_take_precedence_over_spa_mount(client: TestClient) -> None:
    # The SPA is mounted at "/" LAST, so /api/* must still resolve to the API,
    # not be swallowed by the StaticFiles catch-all.
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# --------------------------------------------------------------------------- #
# Lambda handler (Mangum) smoke                                               #
# --------------------------------------------------------------------------- #


def test_lambda_handler_is_callable() -> None:
    from demand_compass.web.lambda_handler import handler

    # Mangum instances are callable (event, context) -> response.
    assert callable(handler)


def test_module_level_app_is_importable() -> None:
    from demand_compass.web.api import app

    assert app is not None
    # The production app is a FastAPI instance with the routes registered.
    paths = {route.path for route in app.routes}
    assert "/api/health" in paths
    assert "/api/catalog" in paths
