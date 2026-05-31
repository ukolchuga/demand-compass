"""Catalog of markets and Sybilion driver categories (SPEC §8.2, Appendix A/B).

This module pins the two reference tables the pipeline is built against:

* **Markets** — the locked v1 candidate set (SPEC §4.5) with their Sybilion ISO
  numeric region codes (Appendix A) and the Google-Trends ``geo`` strings used to
  pull each country's series.
* **Driver categories** — the 48 macro families (Appendix B) passed in
  ``filters.categories`` to *bias which external datasets Sybilion uses to explain*
  a forecast. These are emphatically **not** app-demand primitives: they identify
  attribution datasets, never the input series (see SPEC §2).

The live catalog is fetched and cached at M0 for a sanity check
(:func:`fetch_catalog` / :func:`check_catalog_against_appendix`), but v1 always
ranks the pinned markets and validates driver codes against the 1..48 range, so a
catalog fetch failure degrades cleanly to the built-in constants.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel

from demand_compass import exceptions
from demand_compass.cache import DiskCache
from demand_compass.contracts import Market

if TYPE_CHECKING:
    from collections.abc import Iterable


# --------------------------------------------------------------------------- #
# Appendix A — market region codes (Sybilion ISO numeric)                     #
# --------------------------------------------------------------------------- #

#: ISO α2 country code -> Sybilion region code (ISO numeric). Appendix A.
MARKET_REGION_CODES: dict[str, int] = {
    "DE": 276,
    "AT": 40,
    "CH": 756,
    "NL": 528,
    "GB": 826,
    "US": 840,
    "FR": 250,
}

#: Aggregate "Europe" region code (Appendix A). Kept separate from country codes.
EUROPE_REGION_CODE: int = 1003

#: Aggregate "World" region code (Appendix A). Kept separate from country codes.
WORLD_REGION_CODE: int = 1001

#: ISO α2 -> Google Trends ``geo`` string. Identity-mapped for the v1 markets:
#: Google Trends uses the same ISO alpha-2 codes Sybilion keys regions on.
TRENDS_GEO: dict[str, str] = {iso: iso for iso in MARKET_REGION_CODES}

#: ISO α2 -> primary language code (for DataForSEO ``language_code`` and similar).
#: DACH markets query German; UK/US query English; NL Dutch; FR French.
LANGUAGE_BY_MARKET: dict[str, str] = {
    "DE": "de",
    "AT": "de",
    "CH": "de",
    "GB": "en",
    "US": "en",
    "NL": "nl",
    "FR": "fr",
}


def dataforseo_location_code(iso2: str) -> int:
    """DataForSEO ``location_code`` for an ISO α2 market.

    DataForSEO country location codes are ``2000 + ISO-numeric`` (e.g. Germany 2276,
    United States 2840, United Kingdom 2826), so this derives them from the Appendix A
    region (ISO numeric) codes.

    Raises:
        KeyError: If ``iso2`` is not a known Appendix A market.
    """
    return 2000 + MARKET_REGION_CODES[iso2.upper()]

#: Human-readable labels for the pinned v1 markets (order-preserving below).
_MARKET_LABELS: dict[str, str] = {
    "DE": "Germany",
    "AT": "Austria",
    "CH": "Switzerland",
    "GB": "United Kingdom",
    "US": "United States",
    "NL": "Netherlands",
}

#: Pinned v1 candidate market set (SPEC §4.5), in canonical ranking order:
#: Germany, Austria, Switzerland, United Kingdom, United States, Netherlands.
V1_MARKETS: list[Market] = [
    Market(iso_alpha2=iso, sybilion_region_code=MARKET_REGION_CODES[iso], label=label)
    for iso, label in _MARKET_LABELS.items()
]


# --------------------------------------------------------------------------- #
# Appendix B — Sybilion driver categories (codes 1..48)                       #
# --------------------------------------------------------------------------- #

#: Code -> driver-category name. These are the **live Sybilion category names**
#: (``GET /api/v1/categories``), which the SPEC designates as canonical ("do not
#: hand-transcribe"). They are the macro families passed in ``filters.categories``
#: to bias driver-dataset selection — never app-demand primitives (SPEC §2). The
#: live dimension has **no codes 21 or 22**, so the "1..48" range in SPEC App. B is
#: non-contiguous in practice; :func:`validate_driver_categories` still accepts the
#: full 1..48 input range because submitted ids are not cross-checked on submit.
#: A live :func:`fetch_catalog` is the runtime source of truth;
#: :func:`check_catalog_against_appendix` surfaces any drift.
DRIVER_CATEGORIES: dict[int, str] = {
    # Top-level families.
    1: "Society and environment",
    2: "Economy",
    3: "Economic sectors and enterprises",
    4: "Labour",
    5: "Government",
    6: "Financial Data",
    # Sub-families (parent groupings per the live catalog).
    7: "Population",
    8: "Education, research and culture",
    9: "Income, consumption and living conditions",
    10: "Health",
    11: "Chemicals",
    12: "Environment, Environmental Economic Accounting",
    13: "Traffic accidents",
    14: "Housing",
    15: "Sustainable development indicators",
    16: "Textile and fibres",
    17: "Global risk",
    18: "Wholesale and retail trade",
    19: "Minerals",
    20: "Processed food and consumables",
    # (codes 21 and 22 are absent from the live Sybilion catalog)
    23: "Construction",
    24: "Services",
    25: "Energy",
    26: "Accommodation and food service activities, tourism",
    27: "Industry, manufacturing",
    28: "Agriculture and forestry, fisheries",
    29: "Crafts",
    30: "Transport",
    31: "Enterprises",
    32: "Labour market",
    33: "Labour costs, non-wage costs",
    34: "Earnings",
    35: "Justice",
    36: "Public finance",
    37: "Taxes",
    38: "Public service",
    39: "Bureaucracy costs",
    40: "Equities",
    41: "Bonds",
    42: "Market Indices",
    43: "Trade Performance",
    44: "Sector Indices",
    45: "Interest Rates",
    46: "Commodities",
    47: "Exchange Rates",
    48: "Investment Funds",
}

#: Starter "app primitive type -> driver category codes" heuristic (SPEC App. B).
#: Keys are lowercased so callers can look up case-insensitively; the decompose
#: LLM generalizes from this table when assigning driver categories to primitives.
PRIMITIVE_DRIVER_HEURISTIC: dict[str, list[int]] = {
    "consumer wellness / health": [9, 10],
    "fintech / payments": [9, 40, 42, 45],
    "b2b saas / productivity": [24, 31, 32],
    "e-commerce / retail": [18, 9, 20],
    "education / edtech": [8, 9],
    "travel / hospitality": [26, 9, 47],
    "dev tools": [24, 31],
}


# --------------------------------------------------------------------------- #
# Catalog model + live fetch                                                  #
# --------------------------------------------------------------------------- #


class Catalog(BaseModel):
    """The live Sybilion discovery catalog (regions + thematic categories).

    Both maps are ``code -> name``. ``regions`` is keyed by ISO numeric region
    code, ``categories`` by Appendix B driver-category code. v1 only uses this for
    an M0 sanity check against the built-in Appendix A/B constants.
    """

    regions: dict[int, str]
    categories: dict[int, str]


class _CatalogClient(Protocol):
    """Structural type for the catalog source (e.g. ``SybilionClient``).

    Any object exposing async ``list_regions``/``list_categories`` returning a
    ``list[dict]`` of ``{"id"/"code", "name"}`` entries satisfies this.
    """

    async def list_regions(self) -> list[dict[str, Any]]: ...

    async def list_categories(self) -> list[dict[str, Any]]: ...


def _builtin_catalog() -> Catalog:
    """Return a :class:`Catalog` built from the Appendix A/B constants."""
    regions = {code: iso for iso, code in MARKET_REGION_CODES.items()}
    regions[EUROPE_REGION_CODE] = "Europe"
    regions[WORLD_REGION_CODE] = "World"
    return Catalog(regions=regions, categories=dict(DRIVER_CATEGORIES))


def _index_items(items: list[dict[str, Any]], *key_fields: str) -> dict[int, str]:
    """Index ``items`` into a ``code -> name`` map, preferring ``key_fields`` in order.

    Each item is keyed by the first present, integer-coercible value among
    ``key_fields``; its ``"name"`` becomes the value. Items missing both a usable
    key and a name are skipped rather than raising, so a partial catalog response
    still yields whatever entries are well-formed.
    """
    out: dict[int, str] = {}
    for item in items:
        code: int | None = None
        for field in key_fields:
            value = item.get(field)
            if value is None:
                continue
            try:
                code = int(value)
            except (TypeError, ValueError):
                continue
            break
        if code is None:
            continue
        name = item.get("name")
        if name is None:
            continue
        out[code] = str(name)
    return out


async def fetch_catalog(
    client: _CatalogClient,
    cache: DiskCache | None = None,
) -> Catalog:
    """Fetch (and cache) the live Sybilion catalog, falling back to constants.

    Regions are keyed by their ISO numeric ``"code"`` when present, else ``"id"``;
    categories are keyed by ``"id"``. The result is cached under the ``"catalog"``
    namespace so repeated runs reuse it. On **any** error (network failure, a
    malformed response, an unreachable client) this falls back to the built-in
    Appendix A/B constants so the pipeline never blocks on catalog drift.

    Args:
        client: Any object exposing async ``list_regions``/``list_categories``
            returning ``list[dict]`` entries with ``"id"``/``"code"``/``"name"``.
        cache: Optional disk cache; a hit short-circuits the network call and a
            successful fetch is written back under the ``"catalog"`` namespace.

    Returns:
        The live :class:`Catalog` on success, otherwise the built-in fallback.
    """
    cache_key = DiskCache.make_key("catalog", "v1")
    if cache is not None:
        cached = cache.get_json("catalog", cache_key)
        if isinstance(cached, dict):
            try:
                return Catalog(
                    regions={int(k): str(v) for k, v in cached["regions"].items()},
                    categories={int(k): str(v) for k, v in cached["categories"].items()},
                )
            except (KeyError, AttributeError, TypeError, ValueError):
                pass  # treat a corrupt cache entry as a miss

    try:
        regions_items = await client.list_regions()
        categories_items = await client.list_categories()
        catalog = Catalog(
            regions=_index_items(regions_items, "code", "id"),
            categories=_index_items(categories_items, "id", "code"),
        )
    except Exception:  # noqa: BLE001 — any failure degrades to the built-in catalog
        return _builtin_catalog()

    if cache is not None:
        cache.set_json(
            "catalog",
            cache_key,
            {
                "regions": {str(k): v for k, v in catalog.regions.items()},
                "categories": {str(k): v for k, v in catalog.categories.items()},
            },
        )
    return catalog


# --------------------------------------------------------------------------- #
# Validation helpers                                                          #
# --------------------------------------------------------------------------- #


def validate_driver_categories(codes: Iterable[int]) -> list[int]:
    """Clean a list of driver-category codes to the Appendix B contract.

    Keeps only integers in the valid ``1..48`` range, dedupes while preserving
    first-seen order, then returns the survivors sorted ascending.

    Args:
        codes: Candidate driver-category codes (Appendix B).

    Returns:
        The valid, de-duplicated, ascending-sorted codes.

    Raises:
        exceptions.DecomposeError: If no code survives the 1..48 filter, since a
            primitive must carry at least one valid driver category.
    """
    seen: set[int] = set()
    kept: list[int] = []
    for code in codes:
        try:
            value = int(code)
        except (TypeError, ValueError):
            continue
        if 1 <= value <= 48 and value not in seen:
            seen.add(value)
            kept.append(value)
    if not kept:
        raise exceptions.DecomposeError(
            "no valid Sybilion driver categories (codes must be in Appendix B range 1..48)"
        )
    return sorted(kept)


def region_code_for(iso2: str) -> int:
    """Return the Sybilion region code (Appendix A) for an ISO α2 code.

    Args:
        iso2: ISO alpha-2 country code (case-insensitive).

    Returns:
        The ISO numeric region code.

    Raises:
        KeyError: If ``iso2`` is not a known Appendix A market.
    """
    return MARKET_REGION_CODES[iso2.upper()]


def check_catalog_against_appendix(catalog: Catalog) -> list[str]:
    """Compare a live catalog against the built-in Appendix A/B constants.

    Produces human-readable warnings for any drift between what the live Sybilion
    catalog reports and what the pinned constants expect — a missing region code,
    a missing driver category, or a renamed entry. This is advisory only (M0 sanity
    check): the caller appends these to ``flags`` and never fails on mismatch.

    Args:
        catalog: The live catalog to compare.

    Returns:
        A list of warning strings, empty when the live catalog matches.
    """
    warnings: list[str] = []

    for iso, code in MARKET_REGION_CODES.items():
        if code not in catalog.regions:
            warnings.append(
                f"catalog: region code {code} ({iso}) missing from live catalog"
            )

    for code, expected_name in DRIVER_CATEGORIES.items():
        live_name = catalog.categories.get(code)
        if live_name is None:
            warnings.append(
                f"catalog: driver category {code} ({expected_name!r}) missing from live catalog"
            )
        elif live_name.strip().casefold() != expected_name.strip().casefold():
            warnings.append(
                f"catalog: driver category {code} name mismatch — "
                f"appendix {expected_name!r} vs live {live_name!r}"
            )

    return warnings
