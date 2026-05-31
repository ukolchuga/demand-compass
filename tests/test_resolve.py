"""Tests for the resolve stage (SPEC §8.2).

resolve pins the v1 market set, re-validates each primitive's driver codes, and
runs an *advisory* catalog sanity check that must NEVER fail the run. We inject a
fake Sybilion-shaped client (async ``list_regions``/``list_categories``) so no
network is touched, and prove a catalog mismatch only adds flags.
"""

from __future__ import annotations

from typing import Any

import pytest

from demand_compass import catalog
from demand_compass.config import Settings
from demand_compass.contracts import (
    CategoryPrimitive,
    CompassState,
    IdeaDecomposition,
)
from demand_compass.nodes.resolve import resolve

# --------------------------------------------------------------------------- #
# Fakes                                                                       #
# --------------------------------------------------------------------------- #


class FakeCatalogClient:
    """Async ``list_regions``/``list_categories`` returning canned dicts."""

    def __init__(
        self,
        regions: list[dict[str, Any]] | None = None,
        categories: list[dict[str, Any]] | None = None,
        *,
        explode: bool = False,
    ) -> None:
        self._regions = regions or []
        self._categories = categories or []
        self._explode = explode
        self.region_calls = 0
        self.category_calls = 0

    async def list_regions(self) -> list[dict[str, Any]]:
        self.region_calls += 1
        if self._explode:
            raise RuntimeError("boom")
        return self._regions

    async def list_categories(self) -> list[dict[str, Any]]:
        self.category_calls += 1
        if self._explode:
            raise RuntimeError("boom")
        return self._categories


def _full_regions() -> list[dict[str, Any]]:
    return [{"code": code, "name": iso} for iso, code in catalog.MARKET_REGION_CODES.items()]


def _full_categories() -> list[dict[str, Any]]:
    return [{"id": code, "name": name} for code, name in catalog.DRIVER_CATEGORIES.items()]


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def settings() -> Settings:
    # No sybilion_api_key -> when no client is injected the sanity check is skipped.
    return Settings()


def _decomposition() -> IdeaDecomposition:
    return IdeaDecomposition(
        idea_id="idea_test",
        raw_text="test idea",
        primitives=[
            CategoryPrimitive(
                id="p1",
                label="Primitive one",
                weight=0.5,
                seed_keywords=["alpha one", "beta two", "gamma three"],
                # unsorted + duplicate to prove re-validation sorts/dedupes.
                sybilion_driver_categories=[24, 9, 24],
            ),
            CategoryPrimitive(
                id="p2",
                label="Primitive two",
                weight=0.5,
                seed_keywords=["delta four", "epsilon five", "zeta six"],
                sybilion_driver_categories=[42, 9],
            ),
        ],
    )


@pytest.fixture
def state() -> CompassState:
    return CompassState(
        idea_id="idea_test",
        raw_text="test idea",
        decomposition=_decomposition(),
        flags=["pre-existing flag"],
    )


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #


async def test_resolve_pins_v1_markets(settings: Settings, state: CompassState) -> None:
    result = await resolve(state, settings=settings)
    assert result["markets"] == catalog.V1_MARKETS
    # Confirm the canonical order/identity DE, AT, CH, GB, US, NL.
    assert [m.iso_alpha2 for m in result["markets"]] == ["DE", "AT", "CH", "GB", "US", "NL"]


async def test_resolve_validates_and_sorts_driver_codes(
    settings: Settings, state: CompassState
) -> None:
    result = await resolve(state, settings=settings)
    decomp = result["decomposition"]
    assert decomp.primitives[0].sybilion_driver_categories == [9, 24]  # sorted, deduped
    assert decomp.primitives[1].sybilion_driver_categories == [9, 42]
    assert all(
        1 <= c <= 48
        for p in decomp.primitives
        for c in p.sybilion_driver_categories
    )


async def test_resolve_preserves_existing_flags_when_no_client(
    settings: Settings, state: CompassState
) -> None:
    result = await resolve(state, settings=settings)
    # No sybilion key + no injected client -> sanity check skipped, no new flags.
    assert result["flags"] == ["pre-existing flag"]


async def test_resolve_injected_client_matching_catalog_adds_no_warnings(
    settings: Settings, state: CompassState
) -> None:
    client = FakeCatalogClient(_full_regions(), _full_categories())
    result = await resolve(state, settings=settings, sybilion=client)
    assert result["flags"] == ["pre-existing flag"]
    assert client.region_calls == 1
    assert client.category_calls == 1


async def test_resolve_catalog_mismatch_appends_warnings_without_raising(
    settings: Settings, state: CompassState
) -> None:
    # Drop a region and rename a category -> check_catalog_against_appendix warns.
    regions = [r for r in _full_regions() if r["name"] != "DE"]
    categories = _full_categories()
    categories[0] = {"id": categories[0]["id"], "name": "TOTALLY DIFFERENT NAME"}

    client = FakeCatalogClient(regions, categories)
    result = await resolve(state, settings=settings, sybilion=client)

    # Existing flag preserved; one or more warnings appended.
    assert result["flags"][0] == "pre-existing flag"
    new_flags = result["flags"][1:]
    assert new_flags, "expected catalog mismatch warnings to be appended"
    assert any("catalog" in f for f in new_flags)
    # The run still produced pinned markets and a validated decomposition.
    assert result["markets"] == catalog.V1_MARKETS


async def test_resolve_never_raises_when_client_explodes(
    settings: Settings, state: CompassState
) -> None:
    client = FakeCatalogClient(explode=True)
    # Catalog fetch failure must degrade silently to no warnings.
    result = await resolve(state, settings=settings, sybilion=client)
    assert result["flags"] == ["pre-existing flag"]
    assert result["markets"] == catalog.V1_MARKETS


async def test_resolve_handles_none_decomposition(settings: Settings) -> None:
    state = CompassState(raw_text="x", decomposition=None)
    result = await resolve(state, settings=settings)
    assert result["decomposition"] is None
    assert result["markets"] == catalog.V1_MARKETS
