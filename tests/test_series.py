"""Tests for the series-build node (clients never hit the network).

Covers basket normalization (both scales), the last-complete-month cut, and the
demand-source switch (Google-Trends 0-100 index vs DataForSEO absolute volume),
using an injected fake demand client.
"""

from __future__ import annotations

from datetime import date

import pytest

from demand_compass.config import Settings
from demand_compass.contracts import (
    CategoryPrimitive,
    CompassState,
    IdeaDecomposition,
    Market,
)
from demand_compass.nodes.series import (
    end_at_last_complete_month,
    last_complete_month,
    normalize_basket,
    series_build,
)


def _months(n: int, *, end: date) -> list[str]:
    out: list[str] = []
    y, m = end.year, end.month
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}-01")
        m -= 1
        if m == 0:
            m, y = 12, y - 1
    return list(reversed(out))


# --------------------------------------------------------------------------- #
# normalize_basket                                                            #
# --------------------------------------------------------------------------- #


def test_normalize_index_0_100_default() -> None:
    basket = {
        "kw1": {"2020-01-01": 50.0, "2020-02-01": 100.0},
        "kw2": {"2020-01-01": 0.0},
    }
    out = normalize_basket(basket)  # default scale index_0_100
    assert out["2020-01-01"] == pytest.approx((0.5 + 0.0) / 2)  # mean of 50/100 and 0/100
    assert out["2020-02-01"] == pytest.approx(1.0)  # only kw1 covers; 100/100
    assert all(0.0 <= v <= 1.0 for v in out.values())


def test_normalize_index_0_100_clamps() -> None:
    out = normalize_basket({"k": {"2020-01-01": 250.0, "2020-02-01": -10.0}})
    assert out["2020-01-01"] == 1.0  # clamped high
    assert out["2020-02-01"] == 0.0  # clamped low


def test_normalize_minmax_for_absolute_volume() -> None:
    # Absolute search volume (DataForSEO-style): per-keyword min-max to 0..1.
    basket = {"k": {"2020-01-01": 100.0, "2020-02-01": 200.0, "2020-03-01": 300.0}}
    out = normalize_basket(basket, scale="minmax")
    assert out["2020-01-01"] == pytest.approx(0.0)
    assert out["2020-02-01"] == pytest.approx(0.5)
    assert out["2020-03-01"] == pytest.approx(1.0)


def test_normalize_minmax_flat_series_is_zero() -> None:
    out = normalize_basket({"k": {"2020-01-01": 5.0, "2020-02-01": 5.0}}, scale="minmax")
    assert set(out.values()) == {0.0}


def test_normalize_empty_basket() -> None:
    assert normalize_basket({}) == {}
    assert normalize_basket({"k": {}}, scale="minmax") == {}


# --------------------------------------------------------------------------- #
# last-complete-month cut                                                     #
# --------------------------------------------------------------------------- #


def test_last_complete_month() -> None:
    assert last_complete_month(date(2025, 6, 15)) == date(2025, 5, 1)
    assert last_complete_month(date(2025, 1, 9)) == date(2024, 12, 1)


def test_end_at_last_complete_month_trims_partial_and_future() -> None:
    series = {"2025-03-01": 1.0, "2025-04-01": 2.0, "2025-05-01": 3.0, "2025-06-01": 4.0}
    out = end_at_last_complete_month(series, date(2025, 6, 15))  # last complete = 2025-05
    assert "2025-06-01" not in out
    assert sorted(out)[-1] == "2025-05-01"


# --------------------------------------------------------------------------- #
# series_build demand-source switch (injected fake client)                    #
# --------------------------------------------------------------------------- #


class _FakeDemand:
    """Fake demand client: returns the same monthly series for every keyword."""

    def __init__(self, series: dict[str, float]) -> None:
        self._series = series
        self.calls: list[tuple[tuple[str, ...], str]] = []

    async def fetch_basket(self, keywords: list[str], geo: str) -> dict[str, dict[str, float]]:
        self.calls.append((tuple(keywords), geo))
        return {kw: dict(self._series) for kw in keywords}


class _EmptyDemand:
    """Fake demand client modelling the opaque failure: every basket is empty."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], str]] = []

    async def fetch_basket(self, keywords: list[str], geo: str) -> dict[str, dict[str, float]]:
        self.calls.append((tuple(keywords), geo))
        return {}


def _state() -> CompassState:
    decomp = IdeaDecomposition(
        idea_id="idea_series",
        raw_text="a habit app",
        primitives=[
            CategoryPrimitive(id="p1", label="P1", weight=0.6,
                              seed_keywords=["k one", "k two", "k three"],
                              sybilion_driver_categories=[9]),
            CategoryPrimitive(id="p2", label="P2", weight=0.4,
                              seed_keywords=["m one", "m two", "m three"],
                              sybilion_driver_categories=[10]),
        ],
    )
    return CompassState(
        idea_id=decomp.idea_id, raw_text=decomp.raw_text, decomposition=decomp,
        markets=[Market(iso_alpha2="US", sybilion_region_code=840, label="United States")],
    )


async def test_series_build_dataforseo_uses_minmax_and_builds_0_1_series() -> None:
    # 66 rising ABSOLUTE-volume points ending at the last complete month.
    today = date(2025, 6, 15)
    months = _months(66, end=last_complete_month(today))
    abs_series = {m: float(1000 + i * 10) for i, m in enumerate(months)}
    fake = _FakeDemand(abs_series)
    settings = Settings(demand_source="dataforseo", min_series_points=60)

    result = await series_build(_state(), settings=settings, trends=fake, today=today)

    assert len(result["series"]) == 2  # both primitives x the one market
    s = result["series"][0]
    vals = list(s.observations.values())
    assert len(s.observations) == 66
    # min-max scaled into [0,1] (NOT raw/100, which would all clamp to 1.0)
    assert min(vals) == pytest.approx(0.0)
    assert max(vals) == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in vals)


async def test_series_build_google_trends_uses_index_scale() -> None:
    today = date(2025, 6, 15)
    months = _months(66, end=last_complete_month(today))
    # 0-100 index values -> /100 path keeps the shape (e.g. 50 -> 0.5).
    idx_series = {m: 50.0 for m in months}
    fake = _FakeDemand(idx_series)
    settings = Settings(demand_source="google_trends", min_series_points=60)

    result = await series_build(_state(), settings=settings, trends=fake, today=today)
    s = result["series"][0]
    assert all(v == pytest.approx(0.5) for v in s.observations.values())


# --------------------------------------------------------------------------- #
# Failure surfacing: all-empty baskets -> diagnostic flag + named drop reason  #
# --------------------------------------------------------------------------- #


async def test_series_build_all_empty_baskets_emits_one_diagnostic_hint() -> None:
    """Empty baskets for every cell surface ONE actionable diagnostic flag.

    This is the opaque failure the observability work targets: a run on the
    default google_trends/Apify source returns nothing for every series. The
    returned flags must include exactly one diagnostic naming the demand source
    and pointing at the fix (DEMAND_SOURCE=dataforseo), and each DroppedSeries
    reason must name the active source — never a secret value.
    """
    # Default flaky source active, but reliable DataForSEO creds are present:
    # the canonical "wrong source" situation. _env_file=None keeps it hermetic.
    settings = Settings(
        _env_file=None,
        demand_source="google_trends",
        dataforseo_auth_b64="x",  # presence only; never logged/echoed
        min_series_points=60,
    )
    fake = _EmptyDemand()

    result = await series_build(_state(), settings=settings, trends=fake, today=date(2025, 6, 15))

    # No series built; every cell dropped.
    assert result["series"] == []
    dropped = result["dropped_series"]
    assert len(dropped) == 2  # 2 primitives x 1 market

    # Each drop's reason names the active demand source so it is not opaque.
    for d in dropped:
        assert "google_trends" in d.reason
        assert d.n_points == 0

    # Exactly ONE diagnostic flag, and it points at the DataForSEO fix.
    flags = result["flags"]
    diagnostics = [f for f in flags if "DIAGNOSTIC" in f]
    assert len(diagnostics) == 1, f"expected exactly one diagnostic flag, got: {flags}"
    diag = diagnostics[0]
    assert "google_trends" in diag
    assert "DEMAND_SOURCE=dataforseo" in diag

    # The secret value is never echoed into the flags.
    assert all(f != "x" for f in flags)
    assert all("dataforseo_auth_b64" not in f for f in flags)


async def test_series_build_all_empty_baskets_drop_reason_names_source_dataforseo() -> None:
    """With dataforseo active, the drop reason names dataforseo (not a hard-coded source)."""
    settings = Settings(
        _env_file=None,
        demand_source="dataforseo",
        dataforseo_auth_b64="x",
        min_series_points=60,
    )
    fake = _EmptyDemand()

    result = await series_build(_state(), settings=settings, trends=fake, today=date(2025, 6, 15))

    assert result["series"] == []
    for d in result["dropped_series"]:
        assert "dataforseo" in d.reason
    # Still exactly one diagnostic flag naming the active source.
    diagnostics = [f for f in result["flags"] if "DIAGNOSTIC" in f]
    assert len(diagnostics) == 1
    assert "dataforseo" in diagnostics[0]
