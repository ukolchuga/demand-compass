"""Tests for the Sybilion local validator and payload assembly (SPEC §9).

Covers ``validate_forecast_data`` exhaustively (one violation per case) and
``build_forecast_payload`` (only the locked fields are emitted). No network.
"""

from __future__ import annotations

import math
from datetime import date

import pytest

from demand_compass.clients.sybilion import (
    build_forecast_payload,
    validate_forecast_data,
)
from demand_compass.config import Settings
from demand_compass.contracts import DemandSeries, month_key

# Fixed "now" so recency checks are deterministic. The trailing-12-month window
# is anchored on the first of NOW's month.
NOW = date(2025, 5, 15)


# --------------------------------------------------------------------------- #
# Helpers / fixtures                                                          #
# --------------------------------------------------------------------------- #


def make_timeseries(
    *,
    n: int = 72,
    end: date = date(2025, 4, 1),
    value: float = 0.5,
) -> dict[str, float]:
    """Build a gapless, chronological monthly series of ``n`` points ending at ``end``.

    Ends one month before NOW's month by default, so the latest point sits well
    inside the trailing-12-month window.
    """
    months: list[date] = []
    cur = end
    for _ in range(n):
        months.append(cur)
        # step backwards one month
        cur = date(cur.year - 1, 12, 1) if cur.month == 1 else date(cur.year, cur.month - 1, 1)
    months.reverse()
    return {month_key(m): value for m in months}


def valid_payload(**overrides: object) -> dict:
    """A fully valid forecast payload; ``overrides`` mutate top-level keys."""
    payload: dict = {
        "pipeline_version": "v1",
        "frequency": "monthly",
        "soft_horizon": 6,
        "backtest": False,
        "recency_factor": 0.5,
        "timeseries": make_timeseries(),
        "timeseries_metadata": {
            "title": "AI journaling search demand in Germany",
            "description": "Normalized Google Trends interest for the keyword basket.",
            "keywords": ["ai journal", "dream journal", "mood diary"],
        },
    }
    payload.update(overrides)
    return payload


def fields(problems: list[dict[str, str]]) -> set[str]:
    return {p["field"] for p in problems}


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- #
# Happy path                                                                  #
# --------------------------------------------------------------------------- #


def test_valid_payload_has_no_problems():
    assert validate_forecast_data(valid_payload(), now=NOW) == []


def test_valid_with_both_horizons_hard_lt_soft():
    payload = valid_payload(soft_horizon=6, hard_horizon=3)
    assert validate_forecast_data(payload, now=NOW) == []


def test_returns_list_of_field_message_dicts():
    problems = validate_forecast_data(valid_payload(pipeline_version="vX"), now=NOW)
    assert isinstance(problems, list)
    for p in problems:
        assert set(p.keys()) == {"field", "message"}
        assert isinstance(p["field"], str)
        assert isinstance(p["message"], str)


# --------------------------------------------------------------------------- #
# Top-level scalar violations                                                 #
# --------------------------------------------------------------------------- #


def test_bad_pipeline_version():
    problems = validate_forecast_data(valid_payload(pipeline_version="v2"), now=NOW)
    assert "pipeline_version" in fields(problems)


def test_missing_pipeline_version():
    p = valid_payload()
    del p["pipeline_version"]
    assert "pipeline_version" in fields(validate_forecast_data(p, now=NOW))


def test_bad_frequency():
    problems = validate_forecast_data(valid_payload(frequency="weekly"), now=NOW)
    assert "frequency" in fields(problems)


@pytest.mark.parametrize("bad", [-0.1, 1.5, 2.0, -1.0])
def test_recency_factor_out_of_range(bad: float):
    problems = validate_forecast_data(valid_payload(recency_factor=bad), now=NOW)
    assert "recency_factor" in fields(problems)


@pytest.mark.parametrize("ok", [0.0, 0.5, 1.0])
def test_recency_factor_inclusive_bounds_ok(ok: float):
    problems = validate_forecast_data(valid_payload(recency_factor=ok), now=NOW)
    assert "recency_factor" not in fields(problems)


def test_recency_factor_non_numeric():
    problems = validate_forecast_data(valid_payload(recency_factor="0.5"), now=NOW)
    assert "recency_factor" in fields(problems)


def test_recency_factor_bool_rejected():
    # bool is an int subtype; the validator must reject it as non-numeric.
    problems = validate_forecast_data(valid_payload(recency_factor=True), now=NOW)
    assert "recency_factor" in fields(problems)


def test_recency_factor_missing():
    p = valid_payload()
    del p["recency_factor"]
    assert "recency_factor" in fields(validate_forecast_data(p, now=NOW))


# --------------------------------------------------------------------------- #
# Horizon violations                                                          #
# --------------------------------------------------------------------------- #


def test_missing_both_horizons():
    p = valid_payload()
    del p["soft_horizon"]
    problems = validate_forecast_data(p, now=NOW)
    assert "soft_horizon" in fields(problems)


def test_hard_horizon_alone_is_accepted():
    p = valid_payload()
    del p["soft_horizon"]
    p["hard_horizon"] = 3
    # With only hard_horizon present (and valid) there is no horizon problem.
    problems = validate_forecast_data(p, now=NOW)
    assert "soft_horizon" not in fields(problems)
    assert "hard_horizon" not in fields(problems)


@pytest.mark.parametrize("bad", [0, 13, -1, 100])
def test_soft_horizon_out_of_range(bad: int):
    problems = validate_forecast_data(valid_payload(soft_horizon=bad), now=NOW)
    assert "soft_horizon" in fields(problems)


def test_soft_horizon_non_int():
    problems = validate_forecast_data(valid_payload(soft_horizon=6.0), now=NOW)
    assert "soft_horizon" in fields(problems)


def test_soft_horizon_bool_rejected():
    problems = validate_forecast_data(valid_payload(soft_horizon=True), now=NOW)
    assert "soft_horizon" in fields(problems)


@pytest.mark.parametrize("bad", [0, 13, -1])
def test_hard_horizon_out_of_range(bad: int):
    p = valid_payload(soft_horizon=6, hard_horizon=bad)
    problems = validate_forecast_data(p, now=NOW)
    assert "hard_horizon" in fields(problems)


def test_hard_not_strictly_less_than_soft_equal():
    p = valid_payload(soft_horizon=6, hard_horizon=6)
    problems = validate_forecast_data(p, now=NOW)
    assert "hard_horizon" in fields(problems)


def test_hard_not_strictly_less_than_soft_greater():
    p = valid_payload(soft_horizon=3, hard_horizon=6)
    problems = validate_forecast_data(p, now=NOW)
    assert "hard_horizon" in fields(problems)


# --------------------------------------------------------------------------- #
# Timeseries violations                                                       #
# --------------------------------------------------------------------------- #


def test_too_few_points():
    p = valid_payload(timeseries=make_timeseries(n=59))
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries" in fields(problems)


def test_validate_rejects_too_intermittent_series():
    """> 80% zeros (< 20% non-zero) is rejected locally (matches the server rule).

    Regression for a live run where a mostly-zero Trends series (5 non-zero of 268)
    was only caught by Sybilion's 422; we now reject it before spending a round-trip.
    """
    ts = make_timeseries(n=72, value=0.0)
    for k in sorted(ts)[-5:]:  # only 5/72 (~7%) non-zero
        ts[k] = 10.0
    problems = validate_forecast_data(valid_payload(timeseries=ts), now=NOW)
    assert "timeseries" in fields(problems)
    assert any("intermittent" in p["message"] for p in problems)


def test_validate_accepts_series_with_enough_nonzero():
    """>= 20% non-zero observations is fine (no intermittency problem)."""
    ts = make_timeseries(n=72, value=0.0)
    for k in sorted(ts)[-20:]:  # 20/72 (~28%) non-zero
        ts[k] = 10.0
    problems = validate_forecast_data(valid_payload(timeseries=ts), now=NOW)
    assert not any("intermittent" in p["message"] for p in problems)


def test_exactly_min_points_ok():
    p = valid_payload(timeseries=make_timeseries(n=60))
    assert validate_forecast_data(p, now=NOW) == []


def test_custom_min_points():
    # With min_points=72 a 60-point series is too short.
    p = valid_payload(timeseries=make_timeseries(n=60))
    problems = validate_forecast_data(p, min_points=72, now=NOW)
    assert "timeseries" in fields(problems)


def test_timeseries_not_a_dict():
    p = valid_payload(timeseries=[("2020-01-01", 0.5)])
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries" in fields(problems)


def test_misaligned_month_key():
    ts = make_timeseries(n=72)
    # Replace one key with a mid-month date (not first-of-month).
    first_key = next(iter(ts))
    val = ts.pop(first_key)
    ts["2019-06-15"] = val
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "first-of-month" in msgs


def test_unparseable_key():
    ts = make_timeseries(n=72)
    first_key = next(iter(ts))
    val = ts.pop(first_key)
    ts["not-a-date"] = val
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "first-of-month" in msgs


def test_gap_in_series():
    ts = make_timeseries(n=72, end=date(2025, 4, 1))
    # Remove a middle month -> gap between neighbours.
    middle = list(ts.keys())[30]
    del ts[middle]
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "gap" in msgs.lower() or "non-consecutive" in msgs.lower()


def test_non_finite_value_nan():
    ts = make_timeseries(n=72)
    first_key = next(iter(ts))
    ts[first_key] = math.nan
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "finite" in msgs


def test_non_finite_value_inf():
    ts = make_timeseries(n=72)
    first_key = next(iter(ts))
    ts[first_key] = math.inf
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "finite" in msgs


def test_non_numeric_value():
    ts = make_timeseries(n=72)
    first_key = next(iter(ts))
    ts[first_key] = "high"  # type: ignore[assignment]
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "finite" in msgs


def test_latest_point_in_future():
    # End the series in NOW's own month -> latest > first-of-this-month? Use a
    # future month explicitly.
    ts = make_timeseries(n=72, end=date(2025, 8, 1))  # NOW month is May 2025
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "future" in msgs


def test_latest_point_stale_older_than_12_months():
    # Latest point is 2023-12-01; cutoff for NOW=2025-05 is 2024-05-01 -> stale.
    ts = make_timeseries(n=72, end=date(2023, 12, 1))
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "trailing 12 months" in msgs or "older" in msgs


def test_latest_point_current_month_is_ok():
    # Latest point in NOW's own month (first-of-month) is not "future".
    ts = make_timeseries(n=72, end=date(2025, 5, 1))
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries" not in fields(problems)


def test_latest_point_at_cutoff_edge_ok():
    # NOW=2025-05; trailing window cutoff = 2024-05-01. A series ending exactly
    # at the cutoff must be accepted.
    ts = make_timeseries(n=72, end=date(2024, 5, 1))
    p = valid_payload(timeseries=ts)
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries" not in fields(problems)


def test_strictly_positive_with_negative_value():
    ts = make_timeseries(n=72)
    first_key = next(iter(ts))
    ts[first_key] = -0.3
    p = valid_payload(timeseries=ts, strictly_positive=True)
    problems = validate_forecast_data(p, now=NOW)
    msgs = " ".join(m["message"] for m in problems if m["field"] == "timeseries")
    assert "strictly_positive" in msgs


def test_negative_value_ok_when_not_strictly_positive():
    ts = make_timeseries(n=72)
    first_key = next(iter(ts))
    ts[first_key] = -0.3
    p = valid_payload(timeseries=ts)  # no strictly_positive
    assert "timeseries" not in fields(validate_forecast_data(p, now=NOW))


def test_default_now_is_today_smoke():
    # When now is omitted it defaults to today; a fresh series should be valid.
    today = date.today()
    end = date(today.year, today.month, 1)
    # back off one month to avoid current-month edge if today is the 1st
    end = date(end.year - 1, 12, 1) if end.month == 1 else date(end.year, end.month - 1, 1)
    ts = make_timeseries(n=72, end=end)
    assert validate_forecast_data(valid_payload(timeseries=ts)) == []


# --------------------------------------------------------------------------- #
# Metadata violations                                                         #
# --------------------------------------------------------------------------- #


def test_title_too_short():
    p = valid_payload()
    p["timeseries_metadata"]["title"] = "too short"  # < 20 chars
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.title" in fields(problems)


def test_title_exactly_20_chars_ok():
    p = valid_payload()
    p["timeseries_metadata"]["title"] = "x" * 20
    assert "timeseries_metadata.title" not in fields(validate_forecast_data(p, now=NOW))


def test_title_too_long():
    p = valid_payload()
    p["timeseries_metadata"]["title"] = "x" * 512  # > 511
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.title" in fields(problems)


def test_title_exactly_511_chars_ok():
    p = valid_payload()
    p["timeseries_metadata"]["title"] = "x" * 511
    assert "timeseries_metadata.title" not in fields(validate_forecast_data(p, now=NOW))


def test_title_missing():
    p = valid_payload()
    del p["timeseries_metadata"]["title"]
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.title" in fields(problems)


def test_description_too_long():
    p = valid_payload()
    p["timeseries_metadata"]["description"] = "x" * 2049  # > 2048
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.description" in fields(problems)


def test_description_exactly_2048_ok():
    p = valid_payload()
    p["timeseries_metadata"]["description"] = "x" * 2048
    assert "timeseries_metadata.description" not in fields(validate_forecast_data(p, now=NOW))


def test_description_optional_when_absent():
    p = valid_payload()
    del p["timeseries_metadata"]["description"]
    assert "timeseries_metadata.description" not in fields(validate_forecast_data(p, now=NOW))


def test_too_many_keywords():
    p = valid_payload()
    p["timeseries_metadata"]["keywords"] = [f"kw{i}" for i in range(21)]  # > 20
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.keywords" in fields(problems)


def test_exactly_20_keywords_ok():
    p = valid_payload()
    p["timeseries_metadata"]["keywords"] = [f"kw{i}" for i in range(20)]
    assert "timeseries_metadata.keywords" not in fields(validate_forecast_data(p, now=NOW))


def test_empty_keyword_rejected():
    p = valid_payload()
    p["timeseries_metadata"]["keywords"] = ["ok", ""]  # empty string len 0
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.keywords" in fields(problems)


def test_overlong_keyword_rejected():
    p = valid_payload()
    p["timeseries_metadata"]["keywords"] = ["x" * 256]  # > 255
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata.keywords" in fields(problems)


def test_metadata_not_a_dict():
    p = valid_payload(timeseries_metadata="nope")
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata" in fields(problems)


def test_metadata_missing():
    p = valid_payload()
    del p["timeseries_metadata"]
    problems = validate_forecast_data(p, now=NOW)
    assert "timeseries_metadata" in fields(problems)


# --------------------------------------------------------------------------- #
# build_forecast_payload                                                      #
# --------------------------------------------------------------------------- #


def _demand_series() -> DemandSeries:
    return DemandSeries(
        primitive_id="journaling",
        market_iso="DE",
        observations=make_timeseries(n=72),
        source_blend={"google_trends": 1.0},
    )


def test_build_payload_only_locked_fields(settings: Settings):
    series = _demand_series()
    payload = build_forecast_payload(
        series,
        title="AI journaling search demand in Germany",
        description="desc",
        keywords=["a", "b"],
        regions=[276],
        categories=[9, 10],
        settings=settings,
    )
    assert set(payload.keys()) == {
        "pipeline_version",
        "frequency",
        "soft_horizon",
        "backtest",
        "recency_factor",
        "timeseries",
        "timeseries_metadata",
        "filters",
    }
    # Forbidden fields must never appear.
    assert "hard_horizon" not in payload
    assert "strictly_positive" not in payload


def test_build_payload_values_from_settings(settings: Settings):
    series = _demand_series()
    payload = build_forecast_payload(
        series,
        title="AI journaling search demand in Germany",
        description="desc",
        keywords=["a"],
        regions=[276],
        categories=[9],
        settings=settings,
    )
    assert payload["pipeline_version"] == settings.pipeline_version
    assert payload["frequency"] == settings.frequency
    assert payload["soft_horizon"] == settings.soft_horizon
    assert payload["backtest"] == settings.backtest
    assert payload["recency_factor"] == settings.recency_factor
    assert payload["filters"]["limit"] == settings.filters_limit
    assert payload["filters"]["regions"] == [276]
    assert payload["filters"]["categories"] == [9]


def test_build_payload_timeseries_is_the_observations(settings: Settings):
    series = _demand_series()
    payload = build_forecast_payload(
        series,
        title="AI journaling search demand in Germany",
        description="desc",
        keywords=["a"],
        regions=[276],
        categories=[9],
        settings=settings,
    )
    assert payload["timeseries"] == dict(series.observations)
    # It must be a copy, not the same object, so later mutation is isolated.
    assert payload["timeseries"] is not series.observations


def test_build_payload_truncates_keywords_to_20(settings: Settings):
    series = _demand_series()
    keywords = [f"kw{i}" for i in range(30)]
    payload = build_forecast_payload(
        series,
        title="AI journaling search demand in Germany",
        description="desc",
        keywords=keywords,
        regions=[276],
        categories=[9],
        settings=settings,
    )
    assert payload["timeseries_metadata"]["keywords"] == keywords[:20]
    assert len(payload["timeseries_metadata"]["keywords"]) == 20


def test_build_payload_roundtrips_through_validator(settings: Settings):
    series = _demand_series()
    payload = build_forecast_payload(
        series,
        title="AI journaling search demand in Germany",
        description="Normalized Google Trends interest for the keyword basket.",
        keywords=["ai journal", "dream journal"],
        regions=[276],
        categories=[9, 10],
        settings=settings,
    )
    # The series ends 2025-04; validate against a now that keeps it fresh.
    assert validate_forecast_data(payload, now=NOW) == []
