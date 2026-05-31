"""Tests for the forecast node (SPEC §8.4/§9).

Network is always mocked. The Sybilion client is faked with a plain async object
for most node-level tests (submit/poll/fetch/poll_until_complete); the 402 path
is exercised against the *real* ``SybilionClient`` via ``respx`` so the genuine
HTTP-status -> exception mapping is covered. ``asyncio.sleep`` is monkeypatched to
a no-op everywhere polling could occur so tests stay fast.

Focus areas:

* ``parse_forecast_artifact`` against three artifact shapes:
  (a) the EXPECTED ``{point, quantiles:{p10,p50,p90}, drivers:[...]}`` shape,
  (b) an ALTERNATIVE ``{percentiles:{"0.1","0.5","0.9"}, attributions:{name:weight}}`` shape,
  (c) a shape with neither ``point`` nor ``p50`` -> ``ForecastArtifactSchemaError`` listing the real keys.
* Budget guard raises ``BudgetExceededError`` (and NO submit happens) when the
  ceiling is below ``n_series * credits_per_job``.
* A locally-invalid payload is skipped + flagged (not submitted).
* HTTP 402 -> ``InsufficientCreditsError`` propagates with the top-up link.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from demand_compass.catalog import V1_MARKETS
from demand_compass.config import Settings
from demand_compass.contracts import (
    CategoryPrimitive,
    CompassState,
    DemandSeries,
    Forecast,
    IdeaDecomposition,
    month_key,
)
from demand_compass.exceptions import (
    BudgetExceededError,
    ForecastArtifactSchemaError,
    ForecastJobError,
    ForecastValidationError,
    InsufficientCreditsError,
)
from demand_compass.nodes.forecast import (
    driver_categories_for_series,
    estimate_credits,
    forecast,
    metadata_for_series,
    parse_external_signals,
    parse_forecast_artifact,
)

# --------------------------------------------------------------------------- #
# Builders / fixtures                                                          #
# --------------------------------------------------------------------------- #


def _month_keys(n: int, *, end: date) -> list[str]:
    """Return ``n`` consecutive first-of-month keys ending at ``end``'s month."""
    keys: list[str] = []
    y, m = end.year, end.month
    for _ in range(n):
        keys.append(month_key(date(y, m, 1)))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return list(reversed(keys))


def _valid_observations(n: int = 66, *, end: date) -> dict[str, float]:
    """A gapless monthly series of ``n`` finite points ending at ``end``'s month."""
    keys = _month_keys(n, end=end)
    return {k: float(50 + (i % 7)) for i, k in enumerate(keys)}


# "now" anchored so the latest observation month sits inside the trailing 12 months.
NOW = date(2025, 5, 30)
# The last *complete* month before NOW is 2025-04 — keep the series there so the
# local validator's recency check passes.
SERIES_END = date(2025, 4, 1)


def _decomposition() -> IdeaDecomposition:
    return IdeaDecomposition(
        idea_id="idea_test000000",
        raw_text="a meditation app for busy founders",
        primitives=[
            CategoryPrimitive(
                id="p_wellness",
                label="Consumer wellness",
                weight=0.6,
                seed_keywords=["meditation app", "mindfulness", "sleep tracker"],
                sybilion_driver_categories=[9, 10],
            ),
            CategoryPrimitive(
                id="p_productivity",
                label="Productivity SaaS",
                weight=0.4,
                seed_keywords=["habit tracker", "focus timer", "daily planner"],
                sybilion_driver_categories=[24, 31],
            ),
        ],
    )


def _series_for(primitive_id: str, market_iso: str) -> DemandSeries:
    return DemandSeries(
        primitive_id=primitive_id,
        market_iso=market_iso,
        observations=_valid_observations(66, end=SERIES_END),
        source_blend={"google_trends": 1.0},
    )


def _state(*, n_series: int = 2) -> CompassState:
    """A state with a small decomposition + the v1 markets + valid demand series."""
    decomp = _decomposition()
    # One series per (primitive, market) up to n_series, drawing from DE / GB markets.
    markets = list(V1_MARKETS)
    pairs = [
        ("p_wellness", "DE"),
        ("p_productivity", "DE"),
        ("p_wellness", "GB"),
        ("p_productivity", "GB"),
    ]
    series = [_series_for(pid, iso) for pid, iso in pairs[:n_series]]
    return CompassState(
        idea_id=decomp.idea_id,
        raw_text=decomp.raw_text,
        decomposition=decomp,
        markets=markets,
        series=series,
        flags=["pre-existing flag"],
    )


@pytest.fixture
def settings() -> Settings:
    """Settings with a ceiling comfortably above the test fixtures' spend."""
    return Settings(
        sybilion_api_key="test-key",
        sybilion_base_url="https://api.sybilion.test",
        min_series_points=60,
        credits_per_job=1000,
        credit_ceiling=24000,
        max_concurrent_forecast_jobs=3,
        poll_backoff_seconds=(0.0,),
        poll_timeout_seconds=60.0,
        soft_horizon=6,
    )


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``asyncio.sleep`` a no-op so any polling resolves instantly."""

    async def _instant(_delay: float, *args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _instant)


# --------------------------------------------------------------------------- #
# Fake Sybilion client                                                         #
# --------------------------------------------------------------------------- #


class _Submitted:
    """Minimal stand-in for ``SubmitResult`` (only ``job_id`` is read by the node)."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.poll_url = None
        self.run_id = None
        self.raw: dict[str, Any] = {}


class FakeSybilion:
    """Async fake of ``SybilionClient`` for the forecast lifecycle.

    Records every submitted payload so tests can assert that no submit happened
    where the node must short-circuit (budget guard, local validation failure).
    """

    def __init__(
        self,
        *,
        artifact: dict[str, Any] | None = None,
        artifacts: dict[str, dict[str, Any]] | None = None,
        external_signals: dict[str, Any] | None = None,
        submit_error: Exception | None = None,
        poll_error: Exception | None = None,
    ) -> None:
        self._artifact = artifact
        # Per-series artifacts keyed by job_id, when distinct outputs are needed.
        self._artifacts = artifacts or {}
        # Drivers live in a separate artifact; default to a non-empty one.
        self._external_signals = (
            external_signals if external_signals is not None else _external_signals_artifact()
        )
        self._submit_error = submit_error
        self._poll_error = poll_error
        self.submitted_payloads: list[dict[str, Any]] = []
        self.polled: list[str] = []
        self.fetched: list[tuple[str, str]] = []
        self._counter = 0

    async def submit_forecast(self, payload: dict[str, Any]) -> _Submitted:
        if self._submit_error is not None:
            raise self._submit_error
        self._counter += 1
        job_id = f"job-{self._counter}"
        # Stash the job_id alongside the payload so we can map artifacts per series.
        self.submitted_payloads.append(payload)
        return _Submitted(job_id)

    async def poll_until_complete(
        self, job_id: str, *, backoff: Any, timeout: float
    ) -> Any:
        self.polled.append(job_id)
        if self._poll_error is not None:
            raise self._poll_error
        return None

    async def get_forecast_artifact(
        self, job_id: str, name: str = "forecast.json"
    ) -> dict[str, Any]:
        self.fetched.append((job_id, name))
        if name == "external_signals.json":
            return self._external_signals
        if job_id in self._artifacts:
            return self._artifacts[job_id]
        assert self._artifact is not None, "FakeSybilion has no artifact configured"
        return self._artifact


def _expected_artifact() -> dict[str, Any]:
    """(a) EXPECTED shape: {point, quantiles:{p10,p50,p90}, drivers:[...]}"""
    months = _month_keys(6, end=date(2025, 10, 1))
    point = {m: 60.0 + i for i, m in enumerate(months)}
    return {
        "point": point,
        "quantiles": {
            "p10": {m: 50.0 + i for i, m in enumerate(months)},
            "p50": dict(point),
            "p90": {m: 70.0 + i for i, m in enumerate(months)},
        },
        "drivers": [
            {"name": "Health", "weight": 0.7},
            {"name": "Income, consumption & living conditions", "weight": 0.3},
        ],
    }


def _alternative_artifact() -> dict[str, Any]:
    """(b) ALTERNATIVE forecast.json shape: {percentiles:{"0.1","0.5","0.9"}} (no drivers)."""
    months = _month_keys(6, end=date(2025, 10, 1))
    return {
        "percentiles": {
            "0.1": {m: 50.0 + i for i, m in enumerate(months)},
            "0.5": {m: 60.0 + i for i, m in enumerate(months)},
            "0.9": {m: 70.0 + i for i, m in enumerate(months)},
        },
    }


def _external_signals_artifact() -> dict[str, Any]:
    """Real external_signals.json shape: {"data": {...}, "version": "1.1"}."""
    return {
        "data": {
            "Health": 0.7,
            "Income, consumption and living conditions": 0.3,
        },
        "version": "1.1",
    }


# --------------------------------------------------------------------------- #
# parse_forecast_artifact — adaptive parser                                    #
# --------------------------------------------------------------------------- #


def test_parse_expected_shape() -> None:
    artifact = _expected_artifact()
    fc = parse_forecast_artifact(
        artifact, series_ref="p_wellness::DE", job_id="job-1", soft_horizon=6
    )
    assert isinstance(fc, Forecast)
    assert fc.series_ref == "p_wellness::DE"
    assert fc.job_id == "job-1"
    assert fc.soft_horizon == 6

    # point series is the literal top-level point map (date -> float).
    assert fc.point == artifact["point"]
    assert all(isinstance(v, float) for v in fc.point.values())

    # quantiles carry all three bands and p50 == point.
    assert set(fc.quantiles) == {"p10", "p50", "p90"}
    assert fc.quantiles["p50"] == fc.point
    assert fc.quantiles["p10"] != fc.quantiles["p90"]

    # drivers are NOT in forecast.json — they come from external_signals.json
    # (attached by the node), so the parser yields none.
    assert fc.drivers == []


def test_parse_alternative_shape() -> None:
    artifact = _alternative_artifact()
    fc = parse_forecast_artifact(
        artifact, series_ref="p_wellness::GB", job_id="job-9", soft_horizon=6
    )
    # percentiles container with "0.1"/"0.5"/"0.9" subkeys -> p10/p50/p90.
    assert set(fc.quantiles) == {"p10", "p50", "p90"}
    # point absent -> derived from p50.
    assert fc.point == fc.quantiles["p50"]
    assert fc.point  # non-empty
    # Bands are ordered as supplied (lower < upper at each horizon step).
    months = sorted(fc.point)
    assert fc.quantiles["p10"][months[0]] < fc.quantiles["p90"][months[0]]

    # forecast.json carries no drivers regardless of shape (sourced separately).
    assert fc.drivers == []


def test_parse_neither_point_nor_p50_raises_with_real_keys() -> None:
    """(c) No point and no p50 anywhere -> ForecastArtifactSchemaError(real keys)."""
    artifact = {
        "metadata": {"model": "v1", "trained_at": "2025-01-01"},
        "diagnostics": {"rmse": 1.23},
        "notes": "no usable forecast series here",
    }
    with pytest.raises(ForecastArtifactSchemaError) as excinfo:
        parse_forecast_artifact(
            artifact, series_ref="p_x::DE", job_id="job-err", soft_horizon=6
        )
    err = excinfo.value
    # The error must list the artifact's ACTUAL top-level keys for live pinning.
    assert err.top_level_keys == list(artifact.keys())
    assert set(err.top_level_keys) == {"metadata", "diagnostics", "notes"}
    # It is a ForecastJobError subclass so the node treats it as flag+skip.
    assert isinstance(err, ForecastJobError)


def test_parse_point_only_backfills_p50() -> None:
    """A bare point series (no quantiles) still yields quantiles with p50."""
    months = _month_keys(6, end=date(2025, 10, 1))
    point = {m: 42.0 + i for i, m in enumerate(months)}
    fc = parse_forecast_artifact(
        {"point": point}, series_ref="p::DE", job_id="j", soft_horizon=6
    )
    assert fc.point == point
    assert "p50" in fc.quantiles
    assert fc.quantiles["p50"] == point


def test_parse_native_real_shape_from_fixture() -> None:
    """The REAL Sybilion forecast.json (data.forecast_series, schema v1.1) parses.

    Captured from a live job; this is the ground-truth shape the parser must handle.
    """
    art = json.loads((Path(__file__).parent / "fixtures" / "forecast_real.json").read_text())
    fc = parse_forecast_artifact(art, series_ref="p::DE", job_id="j", soft_horizon=6)
    assert fc.soft_horizon == 6  # taken from data.forecast_horizon
    assert len(fc.point) == 6
    # native real shape carries the 80% band (p10/p90) AND the 90% band (p05/p95).
    assert set(fc.quantiles) == {"p05", "p10", "p50", "p90", "p95"}
    # point == per-month .forecast == p50 (the 0.50 quantile level).
    assert fc.quantiles["p50"] == fc.point
    for m in fc.point:
        # band ordered: 0.05 <= 0.10 <= 0.50 <= 0.90 <= 0.95
        assert (
            fc.quantiles["p05"][m]
            <= fc.quantiles["p10"][m]
            <= fc.point[m]
            <= fc.quantiles["p90"][m]
            <= fc.quantiles["p95"][m]
        )
    # first/last point match the captured values.
    assert fc.point["2026-05-01"] == pytest.approx(62.889636)
    assert fc.point["2026-10-01"] == pytest.approx(64.606218)
    # the 90% band quantiles are the captured 0.05/0.95 levels.
    assert fc.quantiles["p05"]["2026-05-01"] == pytest.approx(53.718282)
    assert fc.quantiles["p95"]["2026-05-01"] == pytest.approx(72.060991)
    # forecast.json carries no drivers.
    assert fc.drivers == []


def test_parse_external_signals_shapes() -> None:
    """external_signals.json -> ranked drivers (empty / dict-of-weights / list)."""
    # Real empty case (no external drivers used).
    assert parse_external_signals({"data": {}, "version": "1.1"}) == []
    # dict-of-{name: weight}; negative weight becomes a non-negative magnitude.
    dict_drivers = parse_external_signals({"data": {"Gas": 0.6, "DXY": -0.4}})
    by_name = {d["name"]: d for d in dict_drivers}
    assert set(by_name) == {"Gas", "DXY"}
    assert by_name["DXY"]["weight"] == pytest.approx(0.4)
    # list-of-dicts with alias keys.
    list_drivers = parse_external_signals({"data": [{"driver_name": "CPI", "score": 0.8}]})
    assert list_drivers[0]["name"] == "CPI"
    assert list_drivers[0]["weight"] == pytest.approx(0.8)


def test_parse_external_signals_native_sybilion_shape() -> None:
    """REAL Sybilion external_signals.json: {uuid: {driver_name, importance.overall.mean}}.

    Captured from a live job; the driver name is the human ``driver_name`` and the
    weight is ``importance.overall.mean`` (NOT the uuid key, NOT 0 for everything).
    """
    art = json.loads(
        (Path(__file__).parent / "fixtures" / "external_signals_real.json").read_text()
    )
    drivers = parse_external_signals(art)
    by_name = {d["name"]: d for d in drivers}
    # human driver names recovered (not the uuid keys)
    assert "CPI by category" in by_name
    assert all(d["name"] != d["id"] for d in drivers)
    # weight comes from importance.overall.mean
    assert by_name["CPI by category"]["weight"] == pytest.approx(70.024996)
    assert by_name["Services - United States of America"]["weight"] == pytest.approx(100.0)
    # a zero-importance driver keeps weight 0 (still listed)
    assert by_name["Energy - United States of America"]["weight"] == 0.0


# --------------------------------------------------------------------------- #
# Pure helpers                                                                 #
# --------------------------------------------------------------------------- #


def test_estimate_credits() -> None:
    assert estimate_credits(3, 1000) == 3000
    assert estimate_credits(0, 1000) == 0


def test_metadata_for_series_floor_and_keywords() -> None:
    decomp = _decomposition()
    market = next(m for m in V1_MARKETS if m.iso_alpha2 == "DE")
    series = _series_for("p_wellness", "DE")
    title, description, keywords = metadata_for_series(
        series, decomp, market, source_label="DataForSEO monthly Google search volume"
    )
    assert len(title) >= 20
    assert "Germany" in title
    assert len(description) <= 2048
    # category label is the first semantic anchor, then the seed search terms
    assert keywords[0] == "Consumer wellness"
    assert keywords[1:] == ["meditation app", "mindfulness", "sleep tracker"]
    # description is source-accurate (no stale "Google Trends" when source differs)
    assert "DataForSEO" in description
    assert "Google Trends" not in description
    # and explicitly asks Sybilion for demand drivers in this market
    assert "drivers" in description.lower()
    assert "Germany" in description


def test_metadata_prefers_driver_keywords_over_seed_keywords() -> None:
    """When a primitive carries driver_keywords, Sybilion's keyword anchor uses them.

    The literal seed (search) terms drive the demand pull; the domain driver-hint
    terms anchor Sybilion's driver search (label first, then driver_keywords).
    """
    decomp = IdeaDecomposition(
        idea_id="idea_dk",
        raw_text="a meditation app",
        primitives=[
            CategoryPrimitive(
                id="med", label="Meditation", weight=0.6,
                seed_keywords=["meditation app", "headspace app", "calm app"],
                driver_keywords=["mental health", "consumer health spending", "stress"],
                sybilion_driver_categories=[10],
            ),
            CategoryPrimitive(
                id="other", label="Other", weight=0.4,
                seed_keywords=["a one", "b two", "c three"],
                sybilion_driver_categories=[9],
            ),
        ],
    )
    market = next(m for m in V1_MARKETS if m.iso_alpha2 == "US")
    series = DemandSeries(
        primitive_id="med", market_iso="US",
        observations=_valid_observations(66, end=SERIES_END),
    )
    _title, _desc, keywords = metadata_for_series(series, decomp, market)
    # label first, then the DOMAIN driver-hint terms — NOT the literal search terms.
    assert keywords[0] == "Meditation"
    assert "mental health" in keywords
    assert "consumer health spending" in keywords
    assert "headspace app" not in keywords  # seed/search term excluded from the anchor


def test_driver_categories_for_series() -> None:
    decomp = _decomposition()
    assert driver_categories_for_series(decomp, "p_wellness") == [9, 10]
    # Unknown primitive -> empty (caller submits with empty categories filter).
    assert driver_categories_for_series(decomp, "p_missing") == []


# --------------------------------------------------------------------------- #
# Budget guard                                                                 #
# --------------------------------------------------------------------------- #


async def test_budget_guard_blocks_before_any_submit(settings: Settings) -> None:
    """Ceiling below n_series * credits_per_job -> BudgetExceededError, no spend."""
    state = _state(n_series=2)  # 2 jobs * 1000 = 2000 credits
    settings = settings.model_copy(update={"credit_ceiling": 1999})
    fake = FakeSybilion(artifact=_expected_artifact())

    with pytest.raises(BudgetExceededError) as excinfo:
        await forecast(state, settings=settings, sybilion=fake, now=NOW)

    err = excinfo.value
    assert err.estimated_credits == 2000
    assert err.ceiling == 1999
    assert err.n_jobs == 2
    # CRITICAL: the guard runs FIRST — nothing was ever submitted.
    assert fake.submitted_payloads == []
    assert fake.polled == []
    assert fake.fetched == []


async def test_budget_guard_allows_exactly_at_ceiling(settings: Settings) -> None:
    """est == ceiling is allowed (guard only fires on strictly greater)."""
    state = _state(n_series=2)  # 2000 credits
    settings = settings.model_copy(update={"credit_ceiling": 2000})
    fake = FakeSybilion(artifact=_expected_artifact())

    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)
    assert len(result["forecasts"]) == 2
    assert len(fake.submitted_payloads) == 2


# --------------------------------------------------------------------------- #
# Happy path                                                                   #
# --------------------------------------------------------------------------- #


async def test_happy_path_submits_polls_fetches_and_parses(
    settings: Settings,
) -> None:
    state = _state(n_series=2)
    fake = FakeSybilion(artifact=_expected_artifact())

    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)

    forecasts = result["forecasts"]
    assert len(forecasts) == 2
    assert {f.series_ref for f in forecasts} == {"p_wellness::DE", "p_productivity::DE"}
    for fc in forecasts:
        assert isinstance(fc, Forecast)
        assert fc.point
        assert "p50" in fc.quantiles
        assert fc.drivers  # attached from external_signals.json
        assert fc.job_id

    # Each job: submit -> poll -> fetch forecast.json + external_signals.json.
    assert len(fake.submitted_payloads) == 2
    assert len(fake.polled) == 2
    assert len(fake.fetched) == 4
    names = [name for _, name in fake.fetched]
    assert names.count("forecast.json") == 2
    assert names.count("external_signals.json") == 2

    # Pre-existing flags are preserved (appended-to, never dropped).
    assert "pre-existing flag" in result["flags"]


async def test_server_validation_error_skips_series_not_fatal(settings: Settings) -> None:
    """A 422 (ForecastValidationError) on submit flags+skips that series, not aborts.

    Regression for a live run where one too-intermittent series' server-side 422
    propagated and killed the whole forecast node.
    """
    state = _state(n_series=2)
    fake = FakeSybilion(
        artifact=_expected_artifact(),
        submit_error=ForecastValidationError(
            [{"field": "timeseries", "message": "intermittent timeseries exceeds 0.8"}]
        ),
    )

    # Must NOT raise — both series are dropped with a flag, run continues.
    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)

    assert result["forecasts"] == []
    drops = [f for f in result["flags"] if "rejected the payload" in f]
    assert len(drops) == 2
    assert all("no spend" in f for f in drops)


async def test_payload_uses_locked_fields(settings: Settings) -> None:
    """Submitted payload is the locked SPEC §9 body and passes local validation."""
    state = _state(n_series=1)
    fake = FakeSybilion(artifact=_expected_artifact())

    await forecast(state, settings=settings, sybilion=fake, now=NOW)

    payload = fake.submitted_payloads[0]
    assert payload["pipeline_version"] == "v1"
    assert payload["frequency"] == "monthly"
    assert payload["soft_horizon"] == 6
    assert "hard_horizon" not in payload
    assert "strictly_positive" not in payload
    assert payload["filters"]["regions"] == [276]  # DE
    assert payload["filters"]["categories"] == [9, 10]
    assert len(payload["timeseries"]) >= 60


# --------------------------------------------------------------------------- #
# Local validation skip (no spend)                                             #
# --------------------------------------------------------------------------- #


async def test_locally_invalid_series_skipped_not_submitted(
    settings: Settings,
) -> None:
    """A series the local validator rejects is flagged and never submitted."""
    state = _state(n_series=2)
    # Use a 'now' far in the future so BOTH series fail the recency check
    # (latest observation older than the trailing 12 months). Local-only, no network.
    stale_now = date(2030, 1, 15)
    fake = FakeSybilion(artifact=_expected_artifact())

    result = await forecast(state, settings=settings, sybilion=fake, now=stale_now)

    assert result["forecasts"] == []
    # CRITICAL: nothing was submitted — the failure was caught locally (free).
    assert fake.submitted_payloads == []
    assert fake.polled == []
    # One skip flag per series, mentioning local validation and "no spend".
    skip_flags = [f for f in result["flags"] if "failed local validation" in f]
    assert len(skip_flags) == 2
    assert all("no spend" in f for f in skip_flags)


async def test_one_invalid_one_valid_only_valid_submitted(
    settings: Settings,
) -> None:
    """Mixed batch: the valid series is submitted, the invalid one is skipped."""
    state = _state(n_series=2)
    # The DemandSeries validator enforces >=60 gapless points at construction, so
    # an invalid *payload* is best produced by an unresolvable market: that series
    # is skipped + flagged pre-submit (no spend), while the good one is submitted.
    bad_series = DemandSeries(
        primitive_id="p_wellness",
        market_iso="ZZ",  # not a resolved market -> skipped pre-submit, no spend
        observations=_valid_observations(66, end=SERIES_END),
    )
    good_series = _series_for("p_productivity", "DE")
    state = state.model_copy(update={"series": [bad_series, good_series]})

    fake = FakeSybilion(artifact=_expected_artifact())
    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)

    # Only the good series was submitted and produced a forecast.
    assert len(fake.submitted_payloads) == 1
    assert len(result["forecasts"]) == 1
    assert result["forecasts"][0].series_ref == "p_productivity::DE"
    # The unresolved-market series was flagged without spend.
    skip_flags = [f for f in result["flags"] if "p_wellness::ZZ" in f]
    assert len(skip_flags) == 1
    assert "no spend" in skip_flags[0]


# --------------------------------------------------------------------------- #
# Per-series job error -> flag + skip (does not sink the run)                  #
# --------------------------------------------------------------------------- #


async def test_unparseable_artifact_flags_and_skips(settings: Settings) -> None:
    """A bad forecast.json for one series flags+skips it (others still succeed)."""
    state = _state(n_series=2)
    # job-1 gets a good artifact, job-2 gets a schema-less artifact.
    fake = FakeSybilion(
        artifacts={
            "job-1": _expected_artifact(),
            "job-2": {"only": {"junk": 1}, "more": "noise"},
        }
    )
    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)

    assert len(fake.submitted_payloads) == 2  # both submitted
    assert len(result["forecasts"]) == 1  # only one parsed
    dropped = [f for f in result["flags"] if "unparseable forecast.json" in f]
    assert len(dropped) == 1
    # The dropped flag carries the real top-level keys for debugging.
    assert "only" in dropped[0] and "more" in dropped[0]


async def test_forecast_job_error_flags_and_skips(settings: Settings) -> None:
    """A ForecastJobError during polling flags+skips that single series."""
    state = _state(n_series=1)
    fake = FakeSybilion(
        artifact=_expected_artifact(),
        poll_error=ForecastJobError("job ended failed; pipeline_error={'code': 'oom'}"),
    )
    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)

    assert result["forecasts"] == []
    job_flags = [f for f in result["flags"] if "job error" in f]
    assert len(job_flags) == 1


# --------------------------------------------------------------------------- #
# 402 -> InsufficientCreditsError propagates (real client via respx)           #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_402_insufficient_credits_propagates(settings: Settings) -> None:
    """HTTP 402 on submit -> InsufficientCreditsError propagates with top-up link.

    Exercises the *real* SybilionClient (no injected client) so the genuine
    402 -> exception mapping is covered, with respx mocking the HTTP layer.
    """
    base = settings.sybilion_base_url.rstrip("/")
    route = respx.post(f"{base}/api/v1/forecasts").mock(
        return_value=httpx.Response(
            402,
            json={
                "error": "insufficient credits",
                "checkout_url": "https://checkout.stripe.com/pay/cs_test_top_up",
            },
        )
    )

    state = _state(n_series=1)
    # No `sybilion=` injected -> the node builds a real SybilionClient from settings.
    with pytest.raises(InsufficientCreditsError) as excinfo:
        await forecast(state, settings=settings, now=NOW)

    assert route.called
    assert excinfo.value.top_up_url == "https://checkout.stripe.com/pay/cs_test_top_up"


@respx.mock
async def test_402_never_retries(settings: Settings) -> None:
    """The 402 path must not retry — exactly one submit attempt hits the wire."""
    base = settings.sybilion_base_url.rstrip("/")
    route = respx.post(f"{base}/api/v1/forecasts").mock(
        return_value=httpx.Response(402, json={"error": "no credits"})
    )

    state = _state(n_series=1)
    with pytest.raises(InsufficientCreditsError):
        await forecast(state, settings=settings, now=NOW)

    assert route.call_count == 1


# --------------------------------------------------------------------------- #
# Empty / degenerate inputs                                                    #
# --------------------------------------------------------------------------- #


async def test_no_series_returns_empty_without_submitting(settings: Settings) -> None:
    state = _state(n_series=2).model_copy(update={"series": []})
    fake = FakeSybilion(artifact=_expected_artifact())
    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)
    assert result["forecasts"] == []
    assert fake.submitted_payloads == []
    # Flags preserved.
    assert result["flags"] == ["pre-existing flag"]


async def test_no_decomposition_skips_with_flag(settings: Settings) -> None:
    state = _state(n_series=1).model_copy(update={"decomposition": None})
    fake = FakeSybilion(artifact=_expected_artifact())
    result = await forecast(state, settings=settings, sybilion=fake, now=NOW)
    assert result["forecasts"] == []
    assert fake.submitted_payloads == []
    assert any("no decomposition" in f for f in result["flags"])
