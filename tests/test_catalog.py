"""Tests for catalog constants and helpers (SPEC §8.2, Appendix A/B).

Focus: region codes match Appendix A, 48 categories, V1_MARKETS order/labels,
validate_driver_categories range/dedupe/raise, fetch_catalog cache + fallback
when the duck-typed client raises, check_catalog_against_appendix warnings,
region_code_for.

Network is never hit — the catalog client is a plain async fake object.
"""

from __future__ import annotations

import pytest

from demand_compass import exceptions
from demand_compass.cache import DiskCache
from demand_compass.catalog import (
    DRIVER_CATEGORIES,
    EUROPE_REGION_CODE,
    MARKET_REGION_CODES,
    PRIMITIVE_DRIVER_HEURISTIC,
    TRENDS_GEO,
    V1_MARKETS,
    WORLD_REGION_CODE,
    Catalog,
    check_catalog_against_appendix,
    fetch_catalog,
    region_code_for,
    validate_driver_categories,
)

# --------------------------------------------------------------------------- #
# Fakes — duck-typed catalog client (no network)                             #
# --------------------------------------------------------------------------- #


class _FakeCatalogClient:
    """Async object satisfying the _CatalogClient protocol."""

    def __init__(self, regions: list[dict], categories: list[dict]) -> None:
        self._regions = regions
        self._categories = categories
        self.regions_calls = 0
        self.categories_calls = 0

    async def list_regions(self) -> list[dict]:
        self.regions_calls += 1
        return self._regions

    async def list_categories(self) -> list[dict]:
        self.categories_calls += 1
        return self._categories


class _RaisingClient:
    """Async client that always raises — exercises the fallback path."""

    def __init__(self) -> None:
        self.regions_calls = 0
        self.categories_calls = 0

    async def list_regions(self) -> list[dict]:
        self.regions_calls += 1
        raise RuntimeError("network down")

    async def list_categories(self) -> list[dict]:  # pragma: no cover - regions raises first
        self.categories_calls += 1
        raise RuntimeError("network down")


# --------------------------------------------------------------------------- #
# Appendix A — region codes                                                   #
# --------------------------------------------------------------------------- #


def test_market_region_codes_match_appendix_a():
    assert MARKET_REGION_CODES == {
        "DE": 276,
        "AT": 40,
        "CH": 756,
        "NL": 528,
        "GB": 826,
        "US": 840,
        "FR": 250,
    }


def test_aggregate_region_codes():
    assert EUROPE_REGION_CODE == 1003
    assert WORLD_REGION_CODE == 1001
    # aggregates are kept separate from country codes
    assert EUROPE_REGION_CODE not in MARKET_REGION_CODES.values()
    assert WORLD_REGION_CODE not in MARKET_REGION_CODES.values()


def test_trends_geo_identity_for_all_markets():
    for iso in MARKET_REGION_CODES:
        assert TRENDS_GEO[iso] == iso


def test_region_code_for_is_case_insensitive():
    assert region_code_for("de") == 276
    assert region_code_for("DE") == 276
    assert region_code_for("us") == 840


def test_region_code_for_unknown_raises_keyerror():
    with pytest.raises(KeyError):
        region_code_for("ZZ")


# --------------------------------------------------------------------------- #
# V1_MARKETS order + labels                                                   #
# --------------------------------------------------------------------------- #


def test_v1_markets_order_and_labels():
    expected = [
        ("DE", "Germany"),
        ("AT", "Austria"),
        ("CH", "Switzerland"),
        ("GB", "United Kingdom"),
        ("US", "United States"),
        ("NL", "Netherlands"),
    ]
    assert [(m.iso_alpha2, m.label) for m in V1_MARKETS] == expected


def test_v1_markets_region_codes_from_appendix():
    for m in V1_MARKETS:
        assert m.sybilion_region_code == MARKET_REGION_CODES[m.iso_alpha2]


def test_v1_markets_has_six_entries():
    assert len(V1_MARKETS) == 6


# --------------------------------------------------------------------------- #
# Appendix B — driver categories                                              #
# --------------------------------------------------------------------------- #


def test_driver_categories_count_is_46():
    # The live Sybilion dimension has 46 categories (codes 21 and 22 are absent).
    assert len(DRIVER_CATEGORIES) == 46


def test_driver_categories_keys_match_live_catalog():
    # 1..48 minus the two codes the live catalog does not expose.
    assert sorted(DRIVER_CATEGORIES.keys()) == [c for c in range(1, 49) if c not in (21, 22)]
    assert 21 not in DRIVER_CATEGORIES
    assert 22 not in DRIVER_CATEGORIES


def test_driver_categories_names_nonempty():
    assert all(isinstance(v, str) and v.strip() for v in DRIVER_CATEGORIES.values())


def test_driver_categories_use_verified_live_names():
    # Locked against GET /api/v1/categories (earlier-fabricated names corrected).
    assert DRIVER_CATEGORIES[9] == "Income, consumption and living conditions"
    assert DRIVER_CATEGORIES[11] == "Chemicals"
    assert DRIVER_CATEGORIES[13] == "Traffic accidents"
    assert DRIVER_CATEGORIES[25] == "Energy"
    assert DRIVER_CATEGORIES[35] == "Justice"
    assert DRIVER_CATEGORIES[46] == "Commodities"


def test_primitive_driver_heuristic_keys_lowercased_and_codes_valid():
    assert set(PRIMITIVE_DRIVER_HEURISTIC) == {
        "consumer wellness / health",
        "fintech / payments",
        "b2b saas / productivity",
        "e-commerce / retail",
        "education / edtech",
        "travel / hospitality",
        "dev tools",
    }
    # spot-check the SPEC App. B starter rows
    assert PRIMITIVE_DRIVER_HEURISTIC["consumer wellness / health"] == [9, 10]
    assert PRIMITIVE_DRIVER_HEURISTIC["fintech / payments"] == [9, 40, 42, 45]
    assert PRIMITIVE_DRIVER_HEURISTIC["b2b saas / productivity"] == [24, 31, 32]
    assert PRIMITIVE_DRIVER_HEURISTIC["e-commerce / retail"] == [18, 9, 20]
    assert PRIMITIVE_DRIVER_HEURISTIC["education / edtech"] == [8, 9]
    assert PRIMITIVE_DRIVER_HEURISTIC["travel / hospitality"] == [26, 9, 47]
    assert PRIMITIVE_DRIVER_HEURISTIC["dev tools"] == [24, 31]


def test_primitive_driver_heuristic_keys_are_all_lowercase():
    for key in PRIMITIVE_DRIVER_HEURISTIC:
        assert key == key.lower()


def test_primitive_driver_heuristic_codes_all_in_range():
    for codes in PRIMITIVE_DRIVER_HEURISTIC.values():
        for c in codes:
            assert 1 <= c <= 48


# --------------------------------------------------------------------------- #
# validate_driver_categories                                                  #
# --------------------------------------------------------------------------- #


def test_validate_driver_categories_keeps_range_dedupes_and_sorts():
    assert validate_driver_categories([10, 9, 10, 24, 9]) == [9, 10, 24]


def test_validate_driver_categories_drops_out_of_range():
    assert validate_driver_categories([0, 9, 49, 48, -3, 100]) == [9, 48]


def test_validate_driver_categories_boundaries():
    assert validate_driver_categories([48, 1]) == [1, 48]


def test_validate_driver_categories_sorts_ascending():
    assert validate_driver_categories([48, 24, 9, 1]) == [1, 9, 24, 48]


def test_validate_driver_categories_empty_raises():
    with pytest.raises(exceptions.DecomposeError):
        validate_driver_categories([])


def test_validate_driver_categories_all_out_of_range_raises():
    with pytest.raises(exceptions.DecomposeError):
        validate_driver_categories([0, 49, 100, -1])


def test_validate_driver_categories_skips_non_int_coercibles():
    # str-int coercible kept; non-coercible skipped (does not crash)
    assert validate_driver_categories([9, "10", "x", None, 24.0]) == [9, 10, 24]


# --------------------------------------------------------------------------- #
# fetch_catalog                                                               #
# --------------------------------------------------------------------------- #


async def test_fetch_catalog_success_keys_by_code_then_id():
    client = _FakeCatalogClient(
        regions=[
            {"code": 276, "id": 1, "name": "Germany"},
            {"id": 2, "name": "NoCode Region"},  # falls back to id
        ],
        categories=[
            {"id": 9, "name": "Income, consumption & living conditions"},
            {"id": 10, "name": "Health"},
        ],
    )
    cat = await fetch_catalog(client)
    assert cat.regions[276] == "Germany"
    assert cat.regions[2] == "NoCode Region"
    assert cat.categories[9].startswith("Income")
    assert cat.categories[10] == "Health"


async def test_fetch_catalog_falls_back_to_constants_when_client_raises():
    client = _RaisingClient()
    cat = await fetch_catalog(client)
    # built-in fallback: region codes from MARKET_REGION_CODES + aggregates
    assert cat.regions[276] == "DE"
    assert cat.regions[EUROPE_REGION_CODE] == "Europe"
    assert cat.regions[WORLD_REGION_CODE] == "World"
    assert cat.categories == dict(DRIVER_CATEGORIES)
    assert len(cat.categories) == 46


async def test_fetch_catalog_writes_to_cache_on_success(tmp_path):
    cache = DiskCache(tmp_path)
    client = _FakeCatalogClient(
        regions=[{"code": 276, "name": "Germany"}],
        categories=[{"id": 9, "name": "Income"}],
    )
    cat1 = await fetch_catalog(client, cache=cache)
    assert client.regions_calls == 1
    # second call should hit the cache, not the client
    cat2 = await fetch_catalog(client, cache=cache)
    assert client.regions_calls == 1  # unchanged -> cache hit
    assert cat1.regions == cat2.regions
    assert cat1.categories == cat2.categories


async def test_fetch_catalog_cache_hit_short_circuits_a_raising_client(tmp_path):
    cache = DiskCache(tmp_path)
    good = _FakeCatalogClient(
        regions=[{"code": 276, "name": "Germany"}],
        categories=[{"id": 9, "name": "Income"}],
    )
    await fetch_catalog(good, cache=cache)
    # Now a raising client must still return the cached catalog, not the fallback.
    raising = _RaisingClient()
    cat = await fetch_catalog(raising, cache=cache)
    assert raising.regions_calls == 0
    assert cat.regions[276] == "Germany"


async def test_fetch_catalog_corrupt_cache_treated_as_miss(tmp_path):
    cache = DiskCache(tmp_path)
    cache_key = DiskCache.make_key("catalog", "v1")
    cache.set_json("catalog", cache_key, {"garbage": True})  # missing regions/categories
    client = _FakeCatalogClient(
        regions=[{"code": 276, "name": "Germany"}],
        categories=[{"id": 9, "name": "Income"}],
    )
    cat = await fetch_catalog(client, cache=cache)
    assert client.regions_calls == 1  # corrupt entry -> fell through to fetch
    assert cat.regions[276] == "Germany"


async def test_fetch_catalog_skips_items_missing_key_or_name():
    client = _FakeCatalogClient(
        regions=[
            {"code": 276, "name": "Germany"},
            {"name": "no-code-no-id"},  # skipped (no usable key)
            {"code": 528},  # skipped (no name)
        ],
        categories=[{"id": 9, "name": "Income"}],
    )
    cat = await fetch_catalog(client)
    assert 276 in cat.regions
    assert 528 not in cat.regions
    assert list(cat.regions.keys()) == [276]


# --------------------------------------------------------------------------- #
# check_catalog_against_appendix                                              #
# --------------------------------------------------------------------------- #


def test_check_catalog_matching_returns_no_warnings():
    # A catalog containing exactly the Appendix A region codes + B categories.
    regions = {code: iso for iso, code in MARKET_REGION_CODES.items()}
    catalog = Catalog(regions=regions, categories=dict(DRIVER_CATEGORIES))
    assert check_catalog_against_appendix(catalog) == []


def test_check_catalog_flags_missing_region():
    regions = {code: iso for iso, code in MARKET_REGION_CODES.items()}
    del regions[276]  # drop DE
    catalog = Catalog(regions=regions, categories=dict(DRIVER_CATEGORIES))
    warnings = check_catalog_against_appendix(catalog)
    assert any("276" in w and "DE" in w for w in warnings)


def test_check_catalog_flags_missing_category():
    cats = dict(DRIVER_CATEGORIES)
    del cats[10]  # drop Health
    catalog = Catalog(
        regions={code: iso for iso, code in MARKET_REGION_CODES.items()},
        categories=cats,
    )
    warnings = check_catalog_against_appendix(catalog)
    assert any("10" in w for w in warnings)


def test_check_catalog_flags_renamed_category():
    cats = dict(DRIVER_CATEGORIES)
    cats[10] = "Wellbeing"  # renamed from "Health"
    catalog = Catalog(
        regions={code: iso for iso, code in MARKET_REGION_CODES.items()},
        categories=cats,
    )
    warnings = check_catalog_against_appendix(catalog)
    assert any("mismatch" in w and "10" in w for w in warnings)


def test_check_catalog_name_compare_is_case_and_space_insensitive():
    cats = dict(DRIVER_CATEGORIES)
    # same name, different case + surrounding whitespace -> NOT a mismatch
    cats[10] = "  health  ".upper()
    catalog = Catalog(
        regions={code: iso for iso, code in MARKET_REGION_CODES.items()},
        categories=cats,
    )
    warnings = check_catalog_against_appendix(catalog)
    assert not any("10" in w for w in warnings)
