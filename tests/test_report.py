"""Tests for nodes/report.py — verdicts + JSON/Markdown report (SPEC §8.7).

Pure node, no network. We build scored ``CompassState`` objects and assert the
verdict logic, the JSON shape (p50 trajectory, p10/p90 bands, >=1 driver, verdict
per market) and that the Markdown carries the v1 demand-only limitation text and
a ranked table.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from demand_compass.config import Settings, VerdictThresholds
from demand_compass.contracts import (
    CategoryPrimitive,
    CompassState,
    DemandSeries,
    DroppedSeries,
    Forecast,
    IdeaDecomposition,
    Market,
    MarketScore,
    Ranking,
    month_key,
)
from demand_compass.nodes.report import (
    LIMITATION_NOTE,
    build_report_json,
    render_markdown,
    report,
    verdict_for,
)

# --------------------------------------------------------------------------- #
# Builders                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def settings() -> Settings:
    return Settings()


def _months(n: int, start: date = date(2024, 1, 1)) -> list[str]:
    keys: list[str] = []
    y, m = start.year, start.month
    for _ in range(n):
        keys.append(month_key(date(y, m, 1)))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return keys


def _band(values: list[float]) -> dict[str, float]:
    return dict(zip(_months(len(values)), values, strict=True))


def make_forecast(
    *,
    primitive_id: str,
    market_iso: str,
    p50: list[float],
    width: float = 0.2,
    drivers: list[dict] | None = None,
) -> Forecast:
    p10 = [v - width / 2 for v in p50]
    p90 = [v + width / 2 for v in p50]
    # The wider 90% band (p05/p95) brackets the 80% band, mirroring the real
    # Sybilion forecast.json which carries both bands.
    p05 = [v - width for v in p50]
    p95 = [v + width for v in p50]
    return Forecast(
        series_ref=f"{primitive_id}::{market_iso}",
        soft_horizon=6,
        point=_band(p50),
        quantiles={
            "p05": _band(p05),
            "p10": _band(p10),
            "p50": _band(p50),
            "p90": _band(p90),
            "p95": _band(p95),
        },
        drivers=drivers if drivers is not None else [{"name": "macro:health", "weight": 1.0}],
        job_id="job",
    )


def make_series(
    *,
    primitive_id: str,
    market_iso: str,
    n: int = 60,
    base: float = 0.2,
    step: float = 0.005,
) -> DemandSeries:
    """A gapless monthly INPUT demand series (0-1) ending just before 2024-01-01.

    Values trend upward toward the forecast start so the aggregated history flows
    into the p50 fan. Months precede the forecast months (which start 2024-01).
    """
    # End at 2023-12-01 so every history month precedes the forecast (2024-01+).
    end = date(2023, 12, 1)
    y, m = end.year, end.month
    months: list[str] = []
    for _ in range(n):
        months.append(month_key(date(y, m, 1)))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    months.reverse()
    observations = {
        mo: min(1.0, max(0.0, base + step * i)) for i, mo in enumerate(months)
    }
    return DemandSeries(
        primitive_id=primitive_id,
        market_iso=market_iso,
        observations=observations,
    )


def make_score(
    *,
    iso: str,
    composite: float,
    slope: float,
    convexity: float = 0.0,
    uncertainty: float = 0.1,
    robustness: float = 0.6,
) -> MarketScore:
    return MarketScore(
        idea_id="idea_x",
        market_iso=iso,
        demand_slope=slope,
        demand_convexity=convexity,
        uncertainty=uncertainty,
        driver_robustness=robustness,
        supply_density=0.5,
        composite_score=composite,
    )


def _state(
    *,
    scores: list[MarketScore],
    forecasts: list[Forecast],
    markets: list[tuple[str, str]],
    series: list[DemandSeries] | None = None,
    dropped: list[DroppedSeries] | None = None,
    flags: list[str] | None = None,
    decomposition: IdeaDecomposition | None = None,
) -> CompassState:
    market_objs = [Market(iso_alpha2=iso, sybilion_region_code=1, label=label) for iso, label in markets]
    ranking = Ranking(idea_id="idea_x", ranked=scores, generated_at=datetime(2026, 5, 30, tzinfo=UTC))
    return CompassState(
        idea_id="idea_x",
        raw_text="an AI dream journal app",
        markets=market_objs,
        decomposition=decomposition,
        series=series or [],
        forecasts=forecasts,
        ranking=ranking,
        dropped_series=dropped or [],
        supply={iso: 0.5 for iso, _ in markets},
        flags=flags or [],
    )


# --------------------------------------------------------------------------- #
# verdict_for()                                                               #
# --------------------------------------------------------------------------- #


def test_verdict_enter_rising_high_composite_low_uncertainty(settings):
    t: VerdictThresholds = settings.verdict_thresholds
    score = make_score(
        iso="DE",
        composite=t.enter_min_composite + 0.1,
        slope=0.5,
        uncertainty=t.max_uncertainty_for_enter - 0.1,
    )
    verdict, rationale = verdict_for(score, settings)
    assert verdict == "enter"
    assert "rising demand" in rationale.lower() or "rising" in rationale.lower()


def test_verdict_skip_declining(settings):
    t = settings.verdict_thresholds
    score = make_score(
        iso="GB",
        composite=t.enter_min_composite + 0.5,  # high composite, but declining
        slope=-0.3,
        uncertainty=0.1,
    )
    verdict, rationale = verdict_for(score, settings)
    assert verdict == "skip"
    assert "declining" in rationale.lower()


def test_verdict_skip_flat(settings):
    t = settings.verdict_thresholds
    score = make_score(iso="US", composite=t.enter_min_composite + 0.5, slope=0.0, uncertainty=0.1)
    verdict, _ = verdict_for(score, settings)
    assert verdict == "skip"


def test_verdict_wait_between_bars(settings):
    # rising, composite clears wait bar but not enter bar -> wait
    t = settings.verdict_thresholds
    mid = (t.wait_min_composite + t.enter_min_composite) / 2
    score = make_score(iso="AT", composite=mid, slope=0.4, uncertainty=0.1)
    verdict, _ = verdict_for(score, settings)
    assert verdict == "wait"


def test_verdict_wait_high_composite_but_band_too_wide(settings):
    # rising + high composite, but uncertainty exceeds the enter ceiling -> wait
    t = settings.verdict_thresholds
    score = make_score(
        iso="CH",
        composite=t.enter_min_composite + 0.2,
        slope=0.5,
        uncertainty=t.max_uncertainty_for_enter + 0.2,
    )
    verdict, rationale = verdict_for(score, settings)
    assert verdict == "wait"
    # rationale should reference the wide band
    assert "uncertainty band" in rationale.lower()


def test_verdict_rationale_mentions_single_driver_fragility(settings):
    t = settings.verdict_thresholds
    score = make_score(
        iso="DE",
        composite=t.enter_min_composite + 0.1,
        slope=0.5,
        uncertainty=0.1,
        robustness=0.0,  # single-driver
    )
    _, rationale = verdict_for(score, settings)
    assert "single-driver" in rationale.lower() or "fragile" in rationale.lower()


# --------------------------------------------------------------------------- #
# build_report_json()                                                         #
# --------------------------------------------------------------------------- #


async def test_build_report_json_shape(settings):
    scores = [
        make_score(iso="DE", composite=0.8, slope=0.5, uncertainty=0.1),
        make_score(iso="US", composite=0.4, slope=0.2, uncertainty=0.2),
        make_score(iso="GB", composite=0.1, slope=-0.3, uncertainty=0.1),
    ]
    forecasts = [
        make_forecast(primitive_id="p", market_iso="DE", p50=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        make_forecast(primitive_id="p", market_iso="US", p50=[1.0, 1.2, 1.4, 1.6, 1.8, 2.0]),
        make_forecast(primitive_id="p", market_iso="GB", p50=[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
    ]
    series = [make_series(primitive_id="p", market_iso=iso) for iso in ("DE", "US", "GB")]
    state = _state(
        scores=scores,
        forecasts=forecasts,
        series=series,
        markets=[("DE", "Germany"), ("US", "United States"), ("GB", "United Kingdom")],
    )

    rj = build_report_json(state, settings)

    assert rj["idea_id"] == "idea_x"
    assert rj["raw_text"] == "an AI dream journal app"
    assert rj["limitation"] == LIMITATION_NOTE
    assert "demand-only" in rj["limitation"]
    assert rj["generated_at"] is not None
    # >= 3 markets, ranking order preserved
    assert len(rj["markets"]) == 3
    assert [m["market"] for m in rj["markets"]] == ["DE", "US", "GB"]

    for m in rj["markets"]:
        # verdict per market
        assert m["verdict"] in {"enter", "wait", "skip"}
        # p50 trajectory present and non-empty
        assert m["p50_trajectory"]
        assert all(isinstance(v, float) for v in m["p50_trajectory"].values())
        # p10/p90 bands present
        assert m["p10_band"]
        assert m["p90_band"]
        # 90% (outer) fan band present and wider than the 80% band
        assert m["p05_band"]
        assert m["p95_band"]
        # band brackets the p50 trajectory at each shared month, and the 90% band
        # brackets the 80% band (outer fan ⊇ inner fan)
        for month, mid in m["p50_trajectory"].items():
            assert m["p05_band"][month] <= m["p10_band"][month] <= mid
            assert mid <= m["p90_band"][month] <= m["p95_band"][month]
        # per-market input demand history present, trimmed to the configured window
        assert m["history"]
        assert all(isinstance(v, float) for v in m["history"].values())
        assert len(m["history"]) <= settings.history_months
        # every history month precedes every forecast month (history flows into fan)
        last_hist = list(m["history"].keys())[-1]
        first_fc = list(m["p50_trajectory"].keys())[0]
        assert last_hist < first_fc
        # >= 1 driver
        assert len(m["top_drivers"]) >= 1
        assert "name" in m["top_drivers"][0]
        # rationale + flags
        assert m["rationale"]
        assert LIMITATION_NOTE in m["flags"]
        assert m["label"]


async def test_build_report_json_label_resolution(settings):
    scores = [make_score(iso="DE", composite=0.8, slope=0.5)]
    forecasts = [make_forecast(primitive_id="p", market_iso="DE", p50=[1.0, 2.0, 3.0])]
    state = _state(scores=scores, forecasts=forecasts, markets=[("DE", "Germany")])
    rj = build_report_json(state, settings)
    assert rj["markets"][0]["label"] == "Germany"


async def test_build_report_json_dropped_and_flags(settings):
    scores = [make_score(iso="DE", composite=0.8, slope=0.5)]
    forecasts = [make_forecast(primitive_id="p", market_iso="DE", p50=[1.0, 2.0, 3.0])]
    dropped = [DroppedSeries(primitive_id="p2", market_iso="AT", reason="series too short", n_points=12)]
    state = _state(
        scores=scores,
        forecasts=forecasts,
        markets=[("DE", "Germany")],
        dropped=dropped,
        flags=["supply: v1 neutral stub (0.5) — ranking is demand-only"],
    )
    rj = build_report_json(state, settings)
    assert len(rj["dropped_series"]) == 1
    assert rj["dropped_series"][0]["market"] == "AT"
    assert rj["dropped_series"][0]["reason"] == "series too short"
    assert any("demand-only" in f for f in rj["flags"])


async def test_build_report_json_weighted_driver_merge(settings):
    # Two primitives in one market; driver weights merge primitive-weighted and the
    # dominant driver surfaces first.
    decomp = IdeaDecomposition(
        idea_id="idea_x",
        raw_text="x",
        primitives=[
            CategoryPrimitive(
                id="a", label="A", weight=0.9,
                seed_keywords=["a1", "a2", "a3"], sybilion_driver_categories=[9],
            ),
            CategoryPrimitive(
                id="b", label="B", weight=0.1,
                seed_keywords=["b1", "b2", "b3"], sybilion_driver_categories=[10],
            ),
        ],
    )
    fc_a = make_forecast(
        primitive_id="a", market_iso="DE", p50=[1.0, 2.0, 3.0],
        drivers=[{"name": "income", "weight": 1.0}],
    )
    fc_b = make_forecast(
        primitive_id="b", market_iso="DE", p50=[1.0, 2.0, 3.0],
        drivers=[{"name": "health", "weight": 1.0}],
    )
    scores = [make_score(iso="DE", composite=0.8, slope=0.5)]
    state = _state(
        scores=scores, forecasts=[fc_a, fc_b], markets=[("DE", "Germany")], decomposition=decomp
    )
    rj = build_report_json(state, settings)
    drivers = rj["markets"][0]["top_drivers"]
    names = [d["name"] for d in drivers]
    assert names[0] == "income"  # weight 0.9 beats 0.1


# --------------------------------------------------------------------------- #
# render_markdown()                                                           #
# --------------------------------------------------------------------------- #


async def test_render_markdown_has_limitation_and_table(settings):
    scores = [
        make_score(iso="DE", composite=0.8, slope=0.5, uncertainty=0.1),
        make_score(iso="US", composite=0.4, slope=0.2, uncertainty=0.2),
        make_score(iso="GB", composite=0.1, slope=-0.3, uncertainty=0.1),
    ]
    forecasts = [
        make_forecast(primitive_id="p", market_iso=iso, p50=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        for iso in ("DE", "US", "GB")
    ]
    state = _state(
        scores=scores,
        forecasts=forecasts,
        markets=[("DE", "Germany"), ("US", "United States"), ("GB", "United Kingdom")],
    )
    rj = build_report_json(state, settings)
    md = render_markdown(rj)

    # H1 with the idea
    assert md.startswith("# ")
    assert "an AI dream journal app" in md
    # v1 demand-only limitation text present and prominent
    assert LIMITATION_NOTE in md
    assert "demand-only" in md
    # ranked table: header row with the documented columns
    assert "| Market | Verdict | Composite | Demand slope | Uncertainty |" in md
    # one ranked row per market, in ranking order
    de_pos = md.index("Germany")
    us_pos = md.index("United States")
    gb_pos = md.index("United Kingdom")
    assert de_pos < us_pos < gb_pos
    # table separator line present
    assert "| ---:" in md or "|---:" in md


async def test_render_markdown_per_market_sections_and_drivers(settings):
    scores = [make_score(iso="DE", composite=0.8, slope=0.5, uncertainty=0.1)]
    forecasts = [
        make_forecast(
            primitive_id="p", market_iso="DE", p50=[1.0, 2.0, 3.0],
            drivers=[{"name": "macro:income", "weight": 0.7}],
        )
    ]
    state = _state(scores=scores, forecasts=forecasts, markets=[("DE", "Germany")])
    rj = build_report_json(state, settings)
    md = render_markdown(rj)
    # trajectory summary, top drivers and rationale rendered
    assert "Trajectory" in md
    assert "Top drivers" in md
    assert "macro:income" in md


async def test_report_node_returns_all_artifacts(settings):
    scores = [
        make_score(iso="DE", composite=0.8, slope=0.5, uncertainty=0.1),
        make_score(iso="US", composite=0.4, slope=0.2, uncertainty=0.2),
        make_score(iso="GB", composite=0.1, slope=-0.3, uncertainty=0.1),
    ]
    forecasts = [
        make_forecast(primitive_id="p", market_iso=iso, p50=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        for iso in ("DE", "US", "GB")
    ]
    flags = ["supply: v1 neutral stub (0.5) — ranking is demand-only"]
    state = _state(
        scores=scores,
        forecasts=forecasts,
        markets=[("DE", "Germany"), ("US", "United States"), ("GB", "United Kingdom")],
        flags=flags,
    )
    out = await report(state, settings=settings)
    assert set(out) == {"report_json", "report_md", "flags"}
    # flags passed through unchanged (never dropped)
    assert out["flags"] == flags
    assert isinstance(out["report_md"], str)
    assert isinstance(out["report_json"], dict)
    # SPEC §12 acceptance recap: >=3 markets each with p50, band, >=1 driver, verdict
    assert len(out["report_json"]["markets"]) >= 3
    for m in out["report_json"]["markets"]:
        assert m["p50_trajectory"] and m["p10_band"] and m["p90_band"]
        assert len(m["top_drivers"]) >= 1
        assert m["verdict"] in {"enter", "wait", "skip"}
    assert LIMITATION_NOTE in out["report_md"]
