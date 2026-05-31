"""FastAPI backend for the Demand Compass agentic UI (DEPLOY.md §2).

One :class:`~fastapi.FastAPI` app serves the vanilla-JS SPA *and* the JSON/SSE API,
so deployed (Lambda + Mangum) and local (``compass serve`` + uvicorn) paths share a
single code path and the SPA makes same-origin relative ``/api/...`` calls (no CORS,
no API-URL injection). :func:`create_app` builds it with optional dependency-injected
:class:`~demand_compass.config.Settings` (for tests); a module-level :data:`app` is
the production instance the Lambda handler imports.

Routes (DEPLOY.md §2):

* ``GET  /api/health``      — liveness + the active decompose provider / demand source.
* ``GET  /api/catalog``     — pinned markets + driver categories (no network).
* ``POST /api/decompose``   — run the real decompose node (Bedrock on the deploy).
* ``GET  /api/report/demo`` — replay the bundled real report verbatim.
* ``POST /api/run``         — run the full pipeline, return ``report_json``.
* ``GET  /api/run/stream``  — SSE: one event per completed pipeline stage, then ``done``.

The SPA is mounted at ``/`` *after* the API routes so ``/api/...`` always wins.

**Lambda reality (DEPLOY.md):** a full live ``/api/run`` can exceed the 15-minute
timeout and Mangum buffers (no true SSE). So on the deploy the reliable interactive
paths are ``/api/decompose`` (live Bedrock) and ``/api/report/demo`` (instant replay);
``/api/run`` is best-effort and the SSE stream degrades to buffered. The UI handles
all of these gracefully.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from demand_compass import catalog as catalog_module
from demand_compass.config import Settings, get_settings
from demand_compass.contracts import CompassState, make_idea_id
from demand_compass.exceptions import (
    BudgetExceededError,
    ConfigError,
    DemandSourceError,
    InsufficientCreditsError,
)
from demand_compass.graph import build_graph, run_pipeline
from demand_compass.nodes.decompose import decompose

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import AsyncIterator

    from demand_compass.contracts import IdeaDecomposition

#: Directory holding the bundled SPA assets (mounted at ``/``).
FRONTEND_DIR: Path = Path(__file__).parent / "frontend"

#: Path to the bundled real prior report served verbatim by ``/api/report/demo``.
DEMO_REPORT_PATH: Path = Path(__file__).parent / "demo_report.json"

#: Pipeline stages in graph order (drives the agentic timeline in the SPA).
PIPELINE_STAGES: tuple[str, ...] = (
    "decompose",
    "resolve",
    "series_build",
    "forecast",
    "supply_estimate",
    "asymmetry_score",
    "report",
)

#: Origins allowed by the dev CORS policy (the deploy is same-origin so CORS is moot).
_LOCALHOST_ORIGINS: tuple[str, ...] = (
    "http://localhost",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://127.0.0.1:8000",
)


# --------------------------------------------------------------------------- #
# Request models (DEPLOY.md §2)                                                #
# --------------------------------------------------------------------------- #


class DecomposeRequest(BaseModel):
    """Body for ``POST /api/decompose``."""

    idea: str = Field(..., min_length=1, description="Free-text app idea to decompose.")


class RunRequest(BaseModel):
    """Body for ``POST /api/run``."""

    idea: str = Field(..., min_length=1, description="Free-text app idea to analyze.")
    markets: list[str] | None = Field(
        default=None,
        description="Optional ISO α2 market filter (defaults to the pinned v1 set).",
    )
    demand_source: str | None = Field(
        default=None,
        description="Optional demand-source override ('dataforseo' | 'google_trends').",
    )


# --------------------------------------------------------------------------- #
# Serializers (CompassState -> JSON-safe stage payloads)                       #
# --------------------------------------------------------------------------- #


def _decomposition_payload(decomposition: IdeaDecomposition | None) -> dict[str, Any]:
    """Serialize a decomposition into the SPA's ``{idea_id, primitives:[...]}`` shape."""
    if decomposition is None:
        return {"idea_id": "", "primitives": []}
    return {
        "idea_id": decomposition.idea_id,
        "primitives": [
            {
                "id": p.id,
                "label": p.label,
                "weight": p.weight,
                "seed_keywords": list(p.seed_keywords),
                "driver_keywords": list(p.driver_keywords),
                "sybilion_driver_categories": list(p.sybilion_driver_categories),
            }
            for p in decomposition.primitives
        ],
    }


def _stage_payload(stage: str, state: CompassState) -> dict[str, Any]:
    """Build the per-stage SSE payload from the accumulated pipeline state.

    Each stage emits only the slice of state it just produced, so the SPA can light
    up the matching timeline row as the event arrives.

    Args:
        stage: The completed pipeline node name (one of :data:`PIPELINE_STAGES`).
        state: The accumulated :class:`CompassState` after that node ran.

    Returns:
        A JSON-safe dict describing the stage's result.
    """
    if stage == "decompose":
        return _decomposition_payload(state.decomposition)
    if stage == "resolve":
        return {
            "markets": [
                {"iso": m.iso_alpha2, "label": m.label, "region_code": m.sybilion_region_code}
                for m in state.markets
            ]
        }
    if stage == "series_build":
        return {
            "built": len(state.series),
            "dropped": len(state.dropped_series),
            "series": [
                {"primitive_id": s.primitive_id, "market_iso": s.market_iso, "points": len(s.observations)}
                for s in state.series
            ],
            "dropped_series": [
                {"primitive_id": d.primitive_id, "market_iso": d.market_iso, "reason": d.reason}
                for d in state.dropped_series
            ],
        }
    if stage == "forecast":
        return {
            "forecasts": len(state.forecasts),
            "detail": [
                {"series_ref": f.series_ref, "drivers": len(f.drivers)}
                for f in state.forecasts
            ],
        }
    if stage == "supply_estimate":
        return {"supply": dict(state.supply)}
    if stage == "asymmetry_score":
        ranking = state.ranking
        return {
            "ranked": [
                {
                    "market_iso": s.market_iso,
                    "composite_score": s.composite_score,
                    "demand_slope": s.demand_slope,
                    "uncertainty": s.uncertainty,
                }
                for s in ranking.ranked
            ]
            if ranking is not None
            else []
        }
    if stage == "report":
        return {"report_json": state.report_json}
    return {}  # pragma: no cover - guarded by PIPELINE_STAGES


def _merge_state(state: CompassState, update: dict[str, Any]) -> CompassState:
    """Merge one node's partial update dict onto ``state``, returning a new state.

    LangGraph's ``astream`` (in ``"updates"`` mode) yields each node's partial dict;
    this folds it into the running :class:`CompassState` so each stage's serializer
    sees the full accumulated state. Unknown keys are ignored defensively.
    """
    merged = {**state.model_dump(), **{k: v for k, v in update.items() if k in CompassState.model_fields}}
    return CompassState.model_validate(merged)


# --------------------------------------------------------------------------- #
# App factory (DEPLOY.md §2)                                                   #
# --------------------------------------------------------------------------- #


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the Demand Compass FastAPI app (DI for tests).

    Wires the JSON/SSE API routes, the dev CORS policy, the error handlers that map
    pipeline exceptions to clean JSON, and finally mounts the SPA at ``/`` (after the
    API routes so ``/api/...`` always resolves first).

    Args:
        settings: Process-wide settings; defaults to :func:`get_settings`. Injected
            settings let tests point at a fake decompose provider / demand source.

    Returns:
        The configured :class:`~fastapi.FastAPI` application.
    """
    settings = settings or get_settings()
    app = FastAPI(
        title="Demand Compass",
        description="Idea in, ranked markets out — agentic demand-timing dashboard.",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(_LOCALHOST_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_error_handlers(app)
    _register_api_routes(app, settings)

    # Mount the SPA LAST so the /api routes above take precedence. ``html=True``
    # serves index.html at "/" and for unknown paths (SPA-friendly). The directory
    # is created if missing so import never fails before the frontend is bundled.
    FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="spa")

    return app


def _register_error_handlers(app: FastAPI) -> None:
    """Map pipeline exceptions to clean JSON responses with sensible status codes.

    * :class:`~demand_compass.exceptions.BudgetExceededError` -> 402 (would overspend).
    * :class:`~demand_compass.exceptions.InsufficientCreditsError` -> 402 (+ top-up URL).
    * :class:`~demand_compass.exceptions.ConfigError` -> 400 (misconfiguration).
    * :class:`~demand_compass.exceptions.DemandSourceError` -> 502 (upstream failure).
    """

    @app.exception_handler(BudgetExceededError)
    async def _budget_handler(_request: Request, exc: BudgetExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=402,
            content={
                "error": "budget_exceeded",
                "message": str(exc),
                "estimated_credits": exc.estimated_credits,
                "ceiling": exc.ceiling,
                "n_jobs": exc.n_jobs,
            },
        )

    @app.exception_handler(InsufficientCreditsError)
    async def _credits_handler(
        _request: Request, exc: InsufficientCreditsError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=402,
            content={
                "error": "insufficient_credits",
                "message": str(exc),
                "top_up_url": exc.top_up_url,
            },
        )

    @app.exception_handler(ConfigError)
    async def _config_handler(_request: Request, exc: ConfigError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": "config_error", "message": str(exc)},
        )

    @app.exception_handler(DemandSourceError)
    async def _demand_source_handler(
        _request: Request, exc: DemandSourceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"error": "demand_source_error", "message": str(exc)},
        )


def _register_api_routes(app: FastAPI, settings: Settings) -> None:
    """Register the ``/api/...`` JSON + SSE routes onto ``app``."""

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        """Liveness probe + the active decompose provider and demand source."""
        return {
            "status": "ok",
            "decompose_provider": settings.decompose_provider,
            "demand_source": settings.demand_source,
        }

    @app.get("/api/catalog")
    async def get_catalog() -> dict[str, Any]:
        """Return the pinned v1 markets + driver categories (no network)."""
        return {
            "markets": [
                {
                    "iso": m.iso_alpha2,
                    "label": m.label,
                    "region_code": m.sybilion_region_code,
                }
                for m in catalog_module.V1_MARKETS
            ],
            "driver_categories": [
                {"code": code, "name": name}
                for code, name in sorted(catalog_module.DRIVER_CATEGORIES.items())
            ],
        }

    @app.post("/api/decompose")
    async def post_decompose(body: DecomposeRequest) -> dict[str, Any]:
        """Run the real decompose node (Bedrock on the deploy) for ``idea``.

        Returns ``{idea_id, primitives:[...]}``. No clients are injected, so the
        decompose node builds its own provider client from ``settings`` (Bedrock uses
        the Lambda's IAM role). A contract failure surfaces as a 422.
        """
        idea = body.idea.strip()
        if not idea:
            raise HTTPException(status_code=400, detail="idea must not be empty")
        idea_id = make_idea_id(idea)
        state = CompassState(idea_id=idea_id, raw_text=idea)
        try:
            update = await decompose(state, settings=settings)
        except (BudgetExceededError, InsufficientCreditsError, ConfigError, DemandSourceError):
            raise  # mapped to clean JSON by the registered exception handlers
        except Exception as exc:  # noqa: BLE001 - normalize provider failures to 422
            raise HTTPException(status_code=422, detail=f"decompose failed: {exc}") from exc
        return _decomposition_payload(update.get("decomposition"))

    @app.get("/api/report/demo")
    async def get_demo_report() -> dict[str, Any]:
        """Replay the bundled real prior report verbatim (instant, offline)."""
        try:
            raw = DEMO_REPORT_PATH.read_text(encoding="utf-8")
        except OSError as exc:
            raise HTTPException(
                status_code=404, detail="demo report not bundled"
            ) from exc
        return json.loads(raw)

    @app.post("/api/run")
    async def post_run(body: RunRequest) -> dict[str, Any]:
        """Run the full pipeline for ``idea`` and return ``report_json``.

        Pipeline exceptions (budget / credits / config / demand-source) propagate to
        the registered handlers, which render them as clean JSON with the right code.
        On Lambda this is best-effort (may exceed the timeout); local ``compass serve``
        runs it to completion.
        """
        run_settings = _settings_for_run(body)
        state = await run_pipeline(body.idea, settings=run_settings)
        return {
            "idea_id": state.idea_id,
            "report_json": state.report_json,
            "dropped_series": len(state.dropped_series),
            "flags": list(state.flags),
        }

    @app.get("/api/run/stream")
    async def run_stream(
        request: Request, idea: str, demand_source: str | None = None
    ) -> EventSourceResponse:
        """Stream the pipeline stage-by-stage as Server-Sent Events.

        Runs the graph node-by-node in graph order (decompose → resolve →
        series_build → forecast → supply_estimate → asymmetry_score → report) via
        :meth:`CompiledStateGraph.astream` and emits one SSE event per completed
        stage carrying that stage's payload, then a final ``"done"`` event with the
        report. Each event is ``{"event": "<stage>", "data": {...}}`` (the ``data``
        field is JSON-encoded for ``EventSourceResponse``).

        True streaming under local uvicorn; on Lambda Mangum buffers, so the client
        receives the whole stream at once — the SPA degrades gracefully and still
        renders the final stages/results.
        """
        run_settings = _settings_for_run(RunRequest(idea=idea, demand_source=demand_source))
        return EventSourceResponse(_stream_pipeline(request, idea, run_settings))

    def _settings_for_run(body: RunRequest) -> Settings:
        """Return settings for a run, applying an optional ``demand_source`` override."""
        if body.demand_source and body.demand_source != settings.demand_source:
            return settings.model_copy(update={"demand_source": body.demand_source})
        return settings


async def _stream_pipeline(
    idea: str, settings: Settings
) -> AsyncIterator[dict[str, str]]:
    """Yield one SSE event per completed pipeline stage, then a final ``done`` event.

    Builds the graph (no injected clients — providers come from ``settings``) and
    streams its ``"updates"`` so each node's partial result is folded into a running
    :class:`CompassState` and serialized into a stage payload. Pipeline exceptions are
    caught and emitted as a terminal ``"error"`` event so the SSE connection closes
    cleanly instead of dropping mid-stream.

    Args:
        idea: The free-text app idea to analyze.
        settings: Process-wide settings (provider + demand source).

    Yields:
        ``EventSourceResponse`` dicts: ``{"event": <stage|done|error>, "data": <json>}``.
    """
    initial = CompassState(idea_id=make_idea_id(idea), raw_text=idea)
    compiled = build_graph(settings)
    state = initial
    try:
        async for chunk in compiled.astream(initial, stream_mode="updates"):
            for node_name, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                state = _merge_state(state, update)
                if node_name in PIPELINE_STAGES:
                    yield {
                        "event": node_name,
                        "data": json.dumps(_stage_payload(node_name, state)),
                    }
    except (
        BudgetExceededError,
        InsufficientCreditsError,
        ConfigError,
        DemandSourceError,
    ) as exc:
        yield {
            "event": "error",
            "data": json.dumps({"error": type(exc).__name__, "message": str(exc)}),
        }
        return
    except Exception as exc:  # noqa: BLE001 - surface any failure as a clean SSE error
        yield {"event": "error", "data": json.dumps({"error": "pipeline_error", "message": str(exc)})}
        return

    yield {
        "event": "done",
        "data": json.dumps(
            {
                "idea_id": state.idea_id,
                "report_json": state.report_json,
                "flags": list(state.flags),
            }
        ),
    }


#: Module-level production app the Lambda handler and ``compass serve`` import.
app = create_app()
