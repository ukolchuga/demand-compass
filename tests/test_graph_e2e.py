"""End-to-end pipeline test (SPEC §12 acceptance) with ALL clients faked.

Drives :func:`demand_compass.graph.run_pipeline` with in-process fakes (the default
``openai_oauth`` decompose provider is exercised — no ``codex`` subprocess is spawned):

* a fake Codex client whose ``complete_structured`` yields 3 weighted primitives,
* a fake Trends client whose ``fetch_basket`` returns a 70+ point monthly series
  for every keyword/geo (clearing the >= 60 floor with margin), and
* a fake Sybilion client whose forecast lifecycle (submit -> poll -> artifact)
  produces a ``forecast.json`` per series (+ ``external_signals.json`` drivers).

Network is never touched: every client is a plain object injected into the graph,
so no httpx call or ``asyncio.sleep`` ever runs. The final :class:`CompassState`
is asserted against the SPEC §12 acceptance bar: >= 3 ranked markets, each with a
p50 trajectory, p10/p90 band, >= 1 driver, and a verdict, and a report that
explicitly labels the v1 demand-only limitation.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from demand_compass.catalog import V1_MARKETS
from demand_compass.clients.sybilion import JobStatus, SubmitResult
from demand_compass.config import Settings
from demand_compass.contracts import CompassState, MarketScore, Ranking
from demand_compass.graph import build_graph, run_pipeline

# --------------------------------------------------------------------------- #
# Settings — fully local, no real keys, no real network                        #
# --------------------------------------------------------------------------- #

#: Reference "today" so the last-complete-month cut is deterministic.
TODAY = date(2025, 6, 15)


def _settings(tmp_path: Any) -> Settings:
    """Build offline settings pointing caches/reports at a temp dir.

    Keys are populated with throwaway sentinels: nodes use injected clients, so
    the keys are never sent anywhere, but ``run`` (and any real-client fallback)
    expects them present.
    """
    return Settings(
        anthropic_api_key="sk-test-anthropic",
        sybilion_api_key="sk-test-sybilion",
        apify_token="apify-test-token",
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )


# --------------------------------------------------------------------------- #
# Fake Anthropic client                                                        #
# --------------------------------------------------------------------------- #


class _ToolUseBlock:
    """Mimics an Anthropic ``tool_use`` content block."""

    def __init__(self, name: str, tool_input: dict[str, Any]) -> None:
        self.type = "tool_use"
        self.name = name
        self.input = tool_input


class _Response:
    """Mimics the object returned by ``messages.create``."""

    def __init__(self, content: list[Any]) -> None:
        self.content = content


#: A 3-primitive decomposition: weights ~sum 1, >= 3 keywords, >= 1 driver each.
_DECOMPOSITION_PAYLOAD: dict[str, Any] = {
    "primitives": [
        {
            "id": "ai_journaling",
            "label": "AI journaling",
            "weight": 0.5,
            "seed_keywords": ["ai journal", "dream journal app", "journaling app"],
            "sybilion_driver_categories": [9, 10],
        },
        {
            "id": "wellness",
            "label": "Wellness",
            "weight": 0.3,
            "seed_keywords": ["wellness app", "meditation", "mindfulness"],
            "sybilion_driver_categories": [9, 10, 24],
        },
        {
            "id": "consumer_ai",
            "label": "Consumer AI",
            "weight": 0.2,
            "seed_keywords": ["ai assistant", "chatbot app", "ai tools"],
            "sybilion_driver_categories": [24, 31],
        },
    ]
}


class _FakeMessages:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> _Response:
        self.calls.append(kwargs)
        block = _ToolUseBlock("emit_decomposition", self._payload)
        return _Response([block])


class FakeAnthropic:
    """Minimal stand-in for ``anthropic.AsyncAnthropic`` (only ``.messages.create``)."""

    def __init__(self, payload: dict[str, Any] = _DECOMPOSITION_PAYLOAD) -> None:
        self.messages = _FakeMessages(payload)

    async def close(self) -> None:  # pragma: no cover - injected client is not closed
        pass


class FakeCodex:
    """Stand-in for ``CodexClient`` (the default ``openai_oauth`` decompose provider).

    Returns the decomposition payload directly from ``complete_structured`` — no
    ``codex`` subprocess is ever spawned.
    """

    def __init__(self, payload: dict[str, Any] = _DECOMPOSITION_PAYLOAD) -> None:
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    async def complete_structured(
        self, prompt: str, *, schema: dict[str, Any], model: str | None = None
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema": schema, "model": model})
        return self._payload


# --------------------------------------------------------------------------- #
# Fake Trends client                                                           #
# --------------------------------------------------------------------------- #


def _last_complete_month(today: date) -> date:
    """First day of the month *before* ``today``'s month (mirrors series.py)."""
    year, month = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
    return date(year, month, 1)


def _add_months(d: date, n: int) -> date:
    """Return ``d`` shifted by ``n`` months (n may be negative), day forced to 1."""
    total = (d.year * 12 + (d.month - 1)) + n
    return date(total // 12, total % 12 + 1, 1)


def _monthly_series(n: int, base: float, step: float) -> dict[str, float]:
    """Build a gapless ``{YYYY-MM-01: value}`` series of ``n`` monthly points.

    The series *ends* at the last complete month relative to ``date.today()`` so
    that, after series_build trims to the last complete month and Sybilion's local
    validator checks the trailing-12-month recency rule, every cell survives no
    matter when the test runs. Values rise linearly from ``base`` (Google-Trends
    0..100 scale) so each cell clears the >= 60 floor and shows a positive slope.
    """
    end = _last_complete_month(date.today())
    start = _add_months(end, -(n - 1))
    out: dict[str, float] = {}
    for i in range(n):
        month_dt = _add_months(start, i)
        value = min(100.0, max(0.0, base + step * i))
        out[f"{month_dt.year:04d}-{month_dt.month:02d}-01"] = value
    return out


class FakeTrends:
    """Fake Trends client: every keyword/geo gets a 70-point monthly series.

    The per-geo ``base``/``step`` differ so markets end up with distinct demand
    levels (and the cross-market min-max normalization has real spread to work
    with). 70 points is comfortably above the >= 60 floor, and after the
    last-complete-month trim there is still ample margin.
    """

    #: geo -> (base, step) so markets diverge in demand level/trend.
    _PROFILES: dict[str, tuple[float, float]] = {
        "DE": (10.0, 1.0),
        "AT": (8.0, 0.8),
        "CH": (6.0, 0.6),
        "GB": (12.0, 0.9),
        "US": (15.0, 1.2),
        "NL": (5.0, 0.5),
    }

    def __init__(self) -> None:
        self.basket_calls: list[tuple[tuple[str, ...], str]] = []

    async def fetch_basket(
        self, keywords: list[str], geo: str
    ) -> dict[str, dict[str, float]]:
        self.basket_calls.append((tuple(keywords), geo))
        base, step = self._PROFILES.get(geo, (10.0, 1.0))
        return {
            kw: _monthly_series(70, base + (idx * 0.3), step)
            for idx, kw in enumerate(keywords)
        }


# --------------------------------------------------------------------------- #
# Fake Sybilion client                                                         #
# --------------------------------------------------------------------------- #


def _forecast_artifact(geo: str) -> dict[str, Any]:
    """Build a representative REAL-shape ``forecast.json`` (schema v1.1) for one series.

    Mirrors the live Sybilion layout: ``data.forecast_series`` maps each forecast
    month to ``{forecast, quantile_forecast:{"0.05".."0.95"}}``. Levels vary by geo
    so composites differ across markets. Drivers are NOT here — they live in
    ``external_signals.json`` (see :func:`_external_signals_artifact`).
    """
    base, _ = FakeTrends._PROFILES.get(geo, (10.0, 1.0))
    level = base / 100.0
    horizon_start = _add_months(_last_complete_month(date.today()), 1)
    months = [
        f"{(d := _add_months(horizon_start, i)).year:04d}-{d.month:02d}-01"
        for i in range(6)
    ]
    series: dict[str, Any] = {}
    for i, m in enumerate(months):
        p50 = round(level + 0.01 * i, 4)
        series[m] = {
            "forecast": p50,
            "quantile_forecast": {
                "0.05": round(p50 - 0.03, 4),
                "0.10": round(p50 - 0.02, 4),
                "0.50": p50,
                "0.90": round(p50 + 0.02, 4),
                "0.95": round(p50 + 0.03, 4),
            },
        }
    return {
        "data": {
            "forecast_start": months[0],
            "forecast_end": months[-1],
            "last_valid_data_index": _last_complete_month(date.today()).isoformat(),
            "forecast_horizon": 6,
            "forecast_series": series,
        },
        "version": "1.1",
    }


def _external_signals_artifact() -> dict[str, Any]:
    """Real ``external_signals.json`` shape carrying driver attributions."""
    return {
        "data": {
            "Income, consumption and living conditions": 0.45,
            "Health": 0.35,
            "Services": 0.20,
        },
        "version": "1.1",
    }


class FakeSybilion:
    """Fake Sybilion client covering the forecast lifecycle + catalog discovery.

    ``submit_forecast`` mints a deterministic job id from the payload's region so
    the artifact can be tailored per market; ``poll_until_complete`` returns a
    completed status immediately (no ``asyncio.sleep`` ever runs); and
    ``get_forecast_artifact`` returns the matching ``forecast.json``.
    """

    #: Sybilion region code -> ISO geo, to route artifacts back to a market.
    _CODE_TO_GEO: dict[int, str] = {
        276: "DE",
        40: "AT",
        756: "CH",
        826: "GB",
        840: "US",
        528: "NL",
    }

    def __init__(self) -> None:
        self.submitted: list[dict[str, Any]] = []
        self._geo_by_job: dict[str, str] = {}

    async def submit_forecast(self, payload: dict[str, Any]) -> SubmitResult:
        self.submitted.append(payload)
        regions = payload.get("filters", {}).get("regions", [])
        code = regions[0] if regions else 0
        geo = self._CODE_TO_GEO.get(code, "DE")
        job_id = f"job-{geo}-{len(self.submitted)}"
        self._geo_by_job[job_id] = geo
        return SubmitResult(job_id=job_id, poll_url=None, run_id=None, raw={})

    async def poll_until_complete(
        self, job_id: str, *, backoff: Any, timeout: float
    ) -> JobStatus:
        return JobStatus(
            job_id=job_id,
            status="completed",
            artifacts=[{"name": "forecast.json"}],
            settled=True,
        )

    async def get_forecast_artifact(
        self, job_id: str, name: str = "forecast.json"
    ) -> dict[str, Any]:
        if name == "external_signals.json":
            return _external_signals_artifact()
        geo = self._geo_by_job.get(job_id, "DE")
        return _forecast_artifact(geo)

    # Catalog discovery (resolve's optional M0 sanity check may call these).
    async def list_regions(self) -> list[dict[str, Any]]:
        return [{"code": 276, "name": "Germany"}, {"code": 840, "name": "United States"}]

    async def list_categories(self) -> list[dict[str, Any]]:
        return [{"id": 9, "name": "Income, consumption & living conditions"}]


# --------------------------------------------------------------------------- #
# Fixtures                                                                      #
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``asyncio.sleep`` a no-op everywhere (defensive: fakes shouldn't sleep)."""
    import asyncio

    async def _instant(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _instant)


@pytest.fixture
def fakes() -> dict[str, Any]:
    """The injected client fakes for one run (codex = default decompose provider)."""
    return {
        "codex": FakeCodex(),
        "trends": FakeTrends(),
        "sybilion": FakeSybilion(),
    }


# --------------------------------------------------------------------------- #
# Tests                                                                         #
# --------------------------------------------------------------------------- #


async def _run(tmp_path: Any, fakes: dict[str, Any]) -> CompassState:
    """Run the whole pipeline with the date pinned via a graph built with today."""
    settings = _settings(tmp_path)
    # ``today`` for series_build defaults to date.today(); inject it via the graph
    # so the last-complete-month cut is deterministic. build_graph wires the node
    # without today, so we patch series.date.today through monkeypatch in callers
    # that need it. Here we rely on the 70-point series being long enough that even
    # with a real "today" trim it stays >= 60.
    return await run_pipeline(
        "an AI dream journal app",
        settings=settings,
        codex=fakes["codex"],
        trends=fakes["trends"],
        sybilion=fakes["sybilion"],
    )


async def test_pipeline_yields_ranking_with_three_plus_markets(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """SPEC §12: a faked run yields a Ranking with >= 3 ranked markets."""
    final = await _run(tmp_path, fakes)

    assert isinstance(final, CompassState)
    assert isinstance(final.ranking, Ranking)
    assert len(final.ranking.ranked) >= 3
    assert all(isinstance(s, MarketScore) for s in final.ranking.ranked)
    # Every ranked market is one of the pinned v1 markets.
    v1_iso = {m.iso_alpha2 for m in V1_MARKETS}
    assert {s.market_iso for s in final.ranking.ranked} <= v1_iso


async def test_ranking_is_sorted_by_composite_desc(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """The ranking is ordered by composite score, highest first."""
    final = await _run(tmp_path, fakes)
    scores = [s.composite_score for s in final.ranking.ranked]
    assert scores == sorted(scores, reverse=True)


async def test_every_market_maps_to_a_verdict(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """SPEC §12: each MarketScore maps to a verdict in the report."""
    final = await _run(tmp_path, fakes)

    assert final.report_json is not None
    markets = final.report_json["markets"]
    assert len(markets) >= 3

    valid = {"enter", "wait", "skip"}
    for m in markets:
        assert m["verdict"] in valid, m
        # The report must carry every ranked market.
    report_isos = {m["market"] for m in markets}
    ranking_isos = {s.market_iso for s in final.ranking.ranked}
    assert report_isos == ranking_isos


async def test_each_market_has_trajectory_band_and_drivers(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """SPEC §12: each market has a p50 trajectory, p10/p90 band, and >= 1 driver."""
    final = await _run(tmp_path, fakes)
    markets = final.report_json["markets"]

    for m in markets:
        assert m["p50_trajectory"], f"{m['market']} missing p50 trajectory"
        assert m["p10_band"], f"{m['market']} missing p10 band"
        assert m["p90_band"], f"{m['market']} missing p90 band"
        assert len(m["top_drivers"]) >= 1, f"{m['market']} has no drivers"
        # The band should bracket reasonable numeric values.
        assert all(isinstance(v, (int, float)) for v in m["p50_trajectory"].values())


async def test_each_market_has_fan_chart_history_and_outer_band(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """Fan chart contract: each market carries input history + the 90% (p05/p95) band.

    The FakeSybilion artifact returns "0.05"/"0.95" levels, so the report's
    ``p05_band``/``p95_band`` populate; the per-market ``history`` aggregates the
    built input series and must precede the forecast horizon (the actual-demand
    line flows into the fan).
    """
    final = await _run(tmp_path, fakes)
    markets = final.report_json["markets"]
    assert len(markets) >= 3

    for m in markets:
        # Outer 90% fan band present and bracketing the inner 80% band at each month.
        assert m["p05_band"], f"{m['market']} missing p05 band"
        assert m["p95_band"], f"{m['market']} missing p95 band"
        for month, mid in m["p50_trajectory"].items():
            assert m["p05_band"][month] <= m["p10_band"][month] <= mid
            assert mid <= m["p90_band"][month] <= m["p95_band"][month]

        # Per-market aggregated input demand history, 0-1 and trimmed to the window.
        assert m["history"], f"{m['market']} missing history"
        assert len(m["history"]) <= 24
        assert all(0.0 <= v <= 1.0 for v in m["history"].values())

        # Every history month precedes every forecast month.
        last_hist = list(m["history"].keys())[-1]
        first_fc = list(m["p50_trajectory"].keys())[0]
        assert last_hist < first_fc, f"{m['market']} history not before forecast"


async def test_report_md_contains_demand_only_limitation(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """SPEC §12: the rendered report explicitly labels the v1 demand-only limitation."""
    final = await _run(tmp_path, fakes)

    assert final.report_md is not None
    # The exact limitation label the report node emits (SPEC §8.5/§8.7).
    assert "demand-only" in final.report_md
    assert "supply stubbed at neutral 0.5" in final.report_md
    # And the structured report carries it too.
    assert "demand-only" in final.report_json["limitation"]


async def test_pipeline_threaded_state_is_populated(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """The full state object is threaded end-to-end and populated by every stage."""
    final = await _run(tmp_path, fakes)

    # decompose -> resolve -> series -> forecast -> supply -> score -> report
    assert final.decomposition is not None
    assert len(final.decomposition.primitives) == 3
    assert len(final.markets) == len(V1_MARKETS)
    # 3 primitives x 6 markets = 18 series, all long enough to survive.
    assert len(final.series) == 3 * len(V1_MARKETS)
    assert final.dropped_series == []
    assert len(final.forecasts) == 3 * len(V1_MARKETS)
    # Supply stub assigned for every market.
    assert set(final.supply) == {m.iso_alpha2 for m in V1_MARKETS}
    assert all(v == 0.5 for v in final.supply.values())
    # The supply stub flag is present.
    assert any("demand-only" in f for f in final.flags)


async def test_clients_were_actually_invoked(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """Each injected fake client was driven by its node (no real network path)."""
    await _run(tmp_path, fakes)

    # decompose made exactly one Codex (openai_oauth) structured call.
    assert len(fakes["codex"].calls) == 1
    codex_call = fakes["codex"].calls[0]
    assert codex_call["schema"]["properties"]["primitives"]["items"]["additionalProperties"] is False

    # series_build pulled a basket per (primitive x market) cell.
    assert len(fakes["trends"].basket_calls) == 3 * len(V1_MARKETS)

    # forecast submitted one job per built series.
    assert len(fakes["sybilion"].submitted) == 3 * len(V1_MARKETS)
    # Each submit payload carries the locked v1 fields.
    for payload in fakes["sybilion"].submitted:
        assert payload["pipeline_version"] == "v1"
        assert payload["frequency"] == "monthly"
        assert payload["filters"]["limit"] == 1000


async def test_run_pipeline_returns_compass_state_not_dict(
    tmp_path: Any, fakes: dict[str, Any]
) -> None:
    """run_pipeline coerces LangGraph's merged dict back into a CompassState."""
    final = await _run(tmp_path, fakes)
    assert isinstance(final, CompassState)
    assert final.idea_id  # deterministic id seeded from raw_text
    assert final.raw_text == "an AI dream journal app"


async def test_build_graph_compiles_without_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_graph() with no settings falls back to get_settings() and compiles."""
    # get_settings reads the environment; ensure required-key absence doesn't crash
    # graph construction (only run() validates keys).
    compiled = build_graph()
    assert compiled is not None
    assert hasattr(compiled, "ainvoke")
