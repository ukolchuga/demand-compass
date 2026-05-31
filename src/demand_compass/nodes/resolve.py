"""resolve stage (SPEC §8.2): pin v1 markets and validate driver codes.

This node performs no scoring or network-critical work. It:

* pins the fixed v1 market set (``catalog.V1_MARKETS``);
* re-validates every primitive's ``sybilion_driver_categories`` (range 1..48,
  dedupe, sort) so downstream forecasting only sees Appendix B codes;
* optionally performs a best-effort *M0 sanity check* against the live Sybilion
  catalog, appending any human-readable mismatch warnings to ``flags``.

The live catalog check is advisory only: it must never fail the run. Any error
(missing API key, network failure, schema drift) is swallowed and the built-in
Appendix A/B constants are used instead.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from demand_compass import catalog

if TYPE_CHECKING:
    from demand_compass.cache import DiskCache
    from demand_compass.config import Settings
    from demand_compass.contracts import (
        CategoryPrimitive,
        CompassState,
        IdeaDecomposition,
    )

log = logging.getLogger(__name__)


async def resolve(
    state: CompassState,
    *,
    settings: Settings,
    sybilion: Any | None = None,
    cache: DiskCache | None = None,
) -> dict[str, Any]:
    """Pin v1 markets and re-validate the decomposition's driver categories.

    Markets are the pinned v1 set (``catalog.V1_MARKETS``). Each primitive's
    ``sybilion_driver_categories`` is re-run through
    :func:`catalog.validate_driver_categories` (range-check 1..48, dedupe,
    sort). Optionally a live catalog is fetched for an M0 sanity check and any
    :func:`catalog.check_catalog_against_appendix` warnings are appended to
    ``flags`` — this check never fails the run.

    Args:
        state: The pipeline state. ``state.decomposition`` is expected to be set
            by the upstream decompose stage.
        settings: Process-wide settings (used to construct a Sybilion client for
            the optional sanity check when one is not injected).
        sybilion: Optional Sybilion client exposing async ``list_regions()`` /
            ``list_categories()``. If injected it is used directly and not
            closed; if ``None`` a client is constructed from ``settings`` for the
            best-effort sanity check.
        cache: Optional on-disk cache passed through to
            :func:`catalog.fetch_catalog`.

    Returns:
        Partial state update: ``markets`` (pinned v1 set), ``decomposition``
        (with validated driver codes), and ``flags`` (existing flags plus any
        catalog-mismatch warnings).
    """
    markets = list(catalog.V1_MARKETS)
    log.info("resolve: pinned %d v1 market(s)", len(markets))

    decomposition = _revalidate_decomposition(state.decomposition)

    warnings = await _catalog_sanity_warnings(
        settings=settings, sybilion=sybilion, cache=cache
    )

    return {
        "markets": markets,
        "decomposition": decomposition,
        "flags": state.flags + warnings,
    }


def _revalidate_decomposition(
    decomposition: IdeaDecomposition | None,
) -> IdeaDecomposition | None:
    """Return a copy of ``decomposition`` with re-validated driver categories.

    Each primitive's ``sybilion_driver_categories`` is re-run through
    :func:`catalog.validate_driver_categories` (keep 1..48, dedupe, sort).
    Returns ``None`` unchanged when no decomposition is present.
    """
    if decomposition is None:
        return None

    validated_primitives: list[CategoryPrimitive] = []
    for primitive in decomposition.primitives:
        codes = catalog.validate_driver_categories(primitive.sybilion_driver_categories)
        validated_primitives.append(
            primitive.model_copy(update={"sybilion_driver_categories": codes})
        )

    return decomposition.model_copy(update={"primitives": validated_primitives})


async def _catalog_sanity_warnings(
    *,
    settings: Settings,
    sybilion: Any | None,
    cache: DiskCache | None,
) -> list[str]:
    """Best-effort M0 catalog sanity check; returns mismatch warnings (never fails)."""
    # Skip network check in mock mode or if no key is present to ensure instant resolution.
    if settings.demand_source == "mock" or not settings.sybilion_api_key:
        return []

    try:
        if sybilion is not None:
            fetched = await catalog.fetch_catalog(sybilion, cache=cache)
            return catalog.check_catalog_against_appendix(fetched)

        if not settings.sybilion_api_key:
            return []

        # Lazy import: the client module is a sibling that may not exist at lint
        # time, and we only need it for this advisory, network-touching check.
        from demand_compass.clients.sybilion import SybilionClient

        async with SybilionClient(
            api_key=settings.sybilion_api_key,
            base_url=settings.sybilion_base_url,
        ) as client:
            fetched = await catalog.fetch_catalog(client, cache=cache)
            return catalog.check_catalog_against_appendix(fetched)
    except Exception:
        # Sanity check is advisory only — never fail the run on a catalog issue.
        return []
