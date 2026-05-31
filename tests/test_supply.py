"""Tests for the supply-estimate stage (SPEC §8.5 — v1 neutral stub).

v1 supply is intentionally stubbed: every market gets the neutral density
(``settings.neutral_supply_density`` == 0.5) and the run is flagged demand-only.
No network is involved.
"""

from __future__ import annotations

import pytest

from demand_compass import catalog
from demand_compass.config import Settings
from demand_compass.contracts import CompassState, Market
from demand_compass.nodes.supply import SUPPLY_STUB_FLAG, supply_estimate


@pytest.fixture
def settings() -> Settings:
    return Settings()


async def test_supply_neutral_density_per_market(settings: Settings) -> None:
    state = CompassState(raw_text="x", markets=list(catalog.V1_MARKETS))
    result = await supply_estimate(state, settings=settings)

    supply = result["supply"]
    assert set(supply) == {m.iso_alpha2 for m in catalog.V1_MARKETS}
    assert all(v == 0.5 for v in supply.values())
    # Tied to the configured constant, not a hard-coded literal in the node.
    assert all(v == settings.neutral_supply_density for v in supply.values())


async def test_supply_appends_demand_only_flag(settings: Settings) -> None:
    state = CompassState(
        raw_text="x",
        markets=list(catalog.V1_MARKETS),
        flags=["existing flag"],
    )
    result = await supply_estimate(state, settings=settings)

    # Existing flags preserved, demand-only stub flag appended (never dropped).
    assert result["flags"][0] == "existing flag"
    assert SUPPLY_STUB_FLAG in result["flags"]
    assert result["flags"] == ["existing flag", SUPPLY_STUB_FLAG]
    # The flag advertises the v1 demand-only limitation.
    assert "demand-only" in SUPPLY_STUB_FLAG
    assert "0.5" in SUPPLY_STUB_FLAG


async def test_supply_respects_custom_neutral_density(settings: Settings) -> None:
    custom = Settings(neutral_supply_density=0.7)
    state = CompassState(raw_text="x", markets=list(catalog.V1_MARKETS))
    result = await supply_estimate(state, settings=custom)
    assert all(v == 0.7 for v in result["supply"].values())


async def test_supply_empty_markets_yields_empty_supply(settings: Settings) -> None:
    state = CompassState(raw_text="x", markets=[])
    result = await supply_estimate(state, settings=settings)
    assert result["supply"] == {}
    # The demand-only flag is still emitted regardless of market count.
    assert SUPPLY_STUB_FLAG in result["flags"]


async def test_supply_keys_by_iso_alpha2(settings: Settings) -> None:
    state = CompassState(
        raw_text="x",
        markets=[Market(iso_alpha2="DE", sybilion_region_code=276, label="Germany")],
    )
    result = await supply_estimate(state, settings=settings)
    assert result["supply"] == {"DE": 0.5}
