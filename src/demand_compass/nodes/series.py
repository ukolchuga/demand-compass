"""series-build node (SPEC §8.3).

For each (primitive × market) cell of the grid this node pulls a Google-Trends
keyword basket via Apify, normalizes it into one 0..1 monthly series, trims it to
end at the last *complete* calendar month, and builds a :class:`contracts.DemandSeries`
when at least ``settings.min_series_points`` gapless monthly points survive. Series
that are too short, fail the gapless validator, or whose Trends pull errors out are
recorded as :class:`contracts.DroppedSeries` and surfaced as flags.

The node follows the dependency-injection pattern (INTERFACES.md): an injected
``trends`` client is used directly and never closed; when ``None`` a
:class:`clients.trends.TrendsClient` is constructed from ``settings``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date
from typing import TYPE_CHECKING, Any

from demand_compass import catalog, observability
from demand_compass.clients.trends import TrendsClient
from demand_compass.contracts import (
    CompassState,
    DemandSeries,
    DroppedSeries,
    Market,
    month_key,
    next_month,
    parse_month_key,
)
from demand_compass.exceptions import DemandSourceError

if TYPE_CHECKING:
    from demand_compass.cache import DiskCache
    from demand_compass.config import Settings
    from demand_compass.contracts import CategoryPrimitive

log = logging.getLogger(__name__)

__all__ = [
    "series_build",
    "normalize_basket",
    "last_complete_month",
    "end_at_last_complete_month",
]

# Cap the number of concurrent Trends pulls so a large grid does not stampede the
# (metered, rate-limited) Apify actor. Each cell still fans out per-keyword inside
# the client, so this is intentionally modest.
_MAX_CONCURRENT_CELLS = 2


def last_complete_month(today: date) -> date:
    """Return the first day of the month *before* ``today``'s month.

    Trends data for the current (partial) calendar month is noisy, so the series
    is always cut at the last fully-elapsed month.
    """
    year, month = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
    return date(year, month, 1)


def _scale_keyword_series(series: dict[str, float], scale: str) -> dict[str, float]:
    """Scale one keyword's monthly series to ``[0, 1]`` per the ``scale`` mode.

    * ``"index_0_100"`` (Google Trends): ``raw / 100`` clamped to ``[0, 1]``.
    * ``"minmax"`` (absolute-volume sources like DataForSEO / Wikipedia): per-keyword
      min-max over the keyword's own history; a flat series collapses to all-zero.
    """
    if scale == "minmax":
        nums: list[float] = []
        for raw in series.values():
            try:
                nums.append(float(raw))
            except (TypeError, ValueError):
                continue
        if not nums:
            return {}
        lo, hi = min(nums), max(nums)
        span = hi - lo
        out: dict[str, float] = {}
        for month, raw in series.items():
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            out[month] = 0.0 if span <= 0 else (value - lo) / span
        return out

    # default: Google Trends 0-100 index -> raw/100 clamped.
    out = {}
    for month, raw in series.items():
        try:
            value = float(raw) / 100.0
        except (TypeError, ValueError):
            continue
        out[month] = min(1.0, max(0.0, value))
    return out


def normalize_basket(
    basket: dict[str, dict[str, float]], scale: str = "index_0_100"
) -> dict[str, float]:
    """Collapse a keyword basket into one 0..1 monthly demand series.

    Each keyword's series is first scaled to ``[0, 1]`` via :func:`_scale_keyword_series`
    (``scale`` = ``"index_0_100"`` for Google Trends' 0-100 index, ``"minmax"`` for
    absolute-volume sources like DataForSEO). The basket value for a month is then the
    mean over the keywords that cover it; months covered by no keyword are dropped.
    Returns a chronologically-keyed ``"YYYY-MM-01" -> float`` dict (values in ``[0, 1]``);
    empty if the basket carries no usable points.
    """
    by_month: dict[str, list[float]] = {}
    for series in basket.values():
        if not series:
            continue
        for month, value in _scale_keyword_series(series, scale).items():
            by_month.setdefault(month, []).append(value)

    if not by_month:
        return {}

    averaged = {month: sum(vals) / len(vals) for month, vals in by_month.items() if vals}
    # Sort chronologically. Months that fail to parse are dropped defensively.
    sortable: list[tuple[date, str, float]] = []
    for month, value in averaged.items():
        try:
            parsed = parse_month_key(month)
        except ValueError:
            continue
        sortable.append((parsed, month, value))
    sortable.sort(key=lambda item: item[0])
    return {month: value for _, month, value in sortable}


def end_at_last_complete_month(series: dict[str, float], today: date) -> dict[str, float]:
    """Keep only months at or before :func:`last_complete_month` of ``today``.

    Returns a chronologically-keyed ``"YYYY-MM-01" -> float`` dict.
    """
    cutoff = last_complete_month(today)
    kept: list[tuple[date, str, float]] = []
    for month, value in series.items():
        try:
            parsed = parse_month_key(month)
        except ValueError:
            continue
        if parsed <= cutoff:
            kept.append((parsed, month, value))
    kept.sort(key=lambda item: item[0])
    return {month: value for _, month, value in kept}


def _has_internal_gap(observations: dict[str, float]) -> bool:
    """True if the chronologically-ordered months are not strictly gapless."""
    parsed = sorted(parse_month_key(k) for k in observations)
    for prev, cur in zip(parsed, parsed[1:], strict=False):
        if cur == prev or next_month(prev) != cur:
            return True
    return False


async def _build_cell(
    primitive: CategoryPrimitive,
    market: Market,
    *,
    trends: Any,
    settings: Settings,
    today: date,
    semaphore: asyncio.Semaphore,
) -> tuple[DemandSeries | None, DroppedSeries | None]:
    """Build one (primitive × market) cell, returning either a series or a drop."""
    cell = f"{primitive.id} x {market.iso_alpha2}"
    async with semaphore:
        geo = catalog.TRENDS_GEO[market.iso_alpha2]
        keywords = primitive.seed_keywords[: settings.max_keywords_per_basket]
        try:
            basket = await trends.fetch_basket(keywords, geo)
        except DemandSourceError as exc:
            # Per-cell demand-source failure at WARNING so it surfaces even without -v.
            reason = f"demand pull failed: {exc}"
            log.warning("series_build: dropped %s — %s", cell, reason)
            return None, DroppedSeries(
                primitive_id=primitive.id,
                market_iso=market.iso_alpha2,
                reason=reason,
                n_points=0,
            )

    scale = "index_0_100" if settings.demand_source == "google_trends" else "minmax"
    monthly = normalize_basket(basket, scale=scale)
    monthly = end_at_last_complete_month(monthly, today)
    n_points = len(monthly)

    if n_points == 0:
        # Name the active demand source in the reason so an empty result is not
        # opaque — it tells the reader which source produced no usable data.
        reason = f"empty basket from {settings.demand_source}: no usable data"
        log.warning("series_build: dropped %s — %s (n_points=0)", cell, reason)
        return None, DroppedSeries(
            primitive_id=primitive.id,
            market_iso=market.iso_alpha2,
            reason=reason,
            n_points=0,
        )

    if n_points < settings.min_series_points:
        reason = "series too short"
        log.info("series_build: dropped %s — %s (n_points=%d)", cell, reason, n_points)
        return None, DroppedSeries(
            primitive_id=primitive.id,
            market_iso=market.iso_alpha2,
            reason=reason,
            n_points=n_points,
        )

    if _has_internal_gap(monthly):
        reason = "series has internal month gaps"
        log.info("series_build: dropped %s — %s (n_points=%d)", cell, reason, n_points)
        return None, DroppedSeries(
            primitive_id=primitive.id,
            market_iso=market.iso_alpha2,
            reason=reason,
            n_points=n_points,
        )

    try:
        built = DemandSeries(
            primitive_id=primitive.id,
            market_iso=market.iso_alpha2,
            observations=monthly,
            source_blend={"google_trends": 1.0},
        )
    except ValueError as exc:
        # DemandSeries enforces gapless/>=60; catch any residual contract failure.
        reason = f"failed DemandSeries validation: {exc}"
        log.info("series_build: dropped %s — %s (n_points=%d)", cell, reason, n_points)
        return None, DroppedSeries(
            primitive_id=primitive.id,
            market_iso=market.iso_alpha2,
            reason=reason,
            n_points=n_points,
        )

    log.info("series_build: built %s (n_points=%d)", cell, n_points)
    return built, None


async def series_build(
    state: CompassState,
    *,
    settings: Settings,
    trends: Any | None = None,
    cache: DiskCache | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Build a monthly demand series for every (primitive × market) cell (SPEC §8.3).

    For each primitive in ``state.decomposition`` and each market in ``state.markets``:
    pull the keyword basket from Trends for that ISO country, normalize it into a 0..1
    monthly series, trim it to the last complete calendar month, and build a
    :class:`contracts.DemandSeries` when ``>= settings.min_series_points`` gapless points
    remain. Short series, internally-gapped series, empty baskets, and Trends failures
    are recorded as :class:`contracts.DroppedSeries` (one flag each). Cells are built
    with bounded concurrency across the grid.

    Args:
        state: The pipeline state (uses ``decomposition`` and ``markets``).
        settings: Process settings (``min_series_points``, Apify config, ...).
        trends: An async Trends client. If ``None`` a :class:`TrendsClient` is built
            from ``settings`` and closed afterwards; if injected it is used directly
            and left open.
        cache: Optional disk cache passed to a self-constructed Trends client.
        today: The reference date for the last-complete-month cut (default ``date.today()``).

    Returns:
        A partial state update::

            {"series": list[DemandSeries], "dropped_series": list[DroppedSeries],
             "flags": state.flags + [<one flag per dropped series>]}
    """
    ref_today = today or date.today()
    decomposition = state.decomposition
    primitives = list(decomposition.primitives) if decomposition is not None else []
    markets = list(state.markets)

    # Nothing to do (no decomposition or no markets) -> empty, idempotent result.
    if not primitives or not markets:
        return {
            "series": [],
            "dropped_series": [],
            "flags": list(state.flags),
        }

    semaphore = asyncio.Semaphore(_MAX_CONCURRENT_CELLS)

    async def _run(client: Any) -> tuple[list[DemandSeries], list[DroppedSeries]]:
        tasks = [
            _build_cell(
                primitive,
                market,
                trends=client,
                settings=settings,
                today=ref_today,
                semaphore=semaphore,
            )
            for primitive in primitives
            for market in markets
        ]
        results = await asyncio.gather(*tasks)
        built: list[DemandSeries] = []
        dropped: list[DroppedSeries] = []
        for series, drop in results:
            if series is not None:
                built.append(series)
            if drop is not None:
                dropped.append(drop)
        return built, dropped

    if trends is not None:
        built, dropped = await _run(trends)
    elif settings.demand_source == "mock":
        log.info("series_build: running in MOCK mode")
        await asyncio.sleep(2)  # Artificial delay for "feel"
        built, dropped = _run_mock(primitives, markets, ref_today)
    elif settings.demand_source == "dataforseo":
        from demand_compass.clients.dataforseo import DataForSEOClient

        async with DataForSEOClient(
            login=settings.dataforseo_login,
            password=settings.dataforseo_password,
            auth_b64=settings.dataforseo_auth_b64,
            base_url=settings.dataforseo_base_url,
            cache=cache,
        ) as df_client:
            built, dropped = await _run(df_client)
    else:
        async with TrendsClient(
            token=settings.apify_token,
            actor=settings.apify_trends_actor,
            base_url=settings.apify_base_url,
            cache=cache,
            timeframe=settings.trends_timeframe,
            max_concurrency=settings.apify_max_concurrency,
            actor_memory_mb=settings.apify_actor_memory_mb,
        ) as trends_client:
            built, dropped = await _run(trends_client)

    new_flags = [
        f"series dropped {d.primitive_id} x {d.market_iso}: {d.reason} (n_points={d.n_points})"
        for d in dropped
    ]

    total_cells = len(primitives) * len(markets)
    empty_marker = f"empty basket from {settings.demand_source}"
    n_empty = sum(1 for d in dropped if d.reason.startswith(empty_marker))
    log.info(
        "series_build: built %d / dropped %d (of %d cells; %d empty baskets from %s)",
        len(built),
        len(dropped),
        total_cells,
        n_empty,
        settings.demand_source,
    )

    # When at least half the grid came back as empty baskets, the run almost
    # certainly used the wrong / flaky demand source. Append ONE prominent
    # diagnostic flag (built from config_hints) so the report itself tells the
    # user how to fix it (e.g. set DEMAND_SOURCE=dataforseo) — never a secret.
    if total_cells > 0 and n_empty * 2 >= total_cells:
        hints = observability.config_hints(settings)
        hint_suffix = f" — {hints[0]}" if hints else ""
        diagnostic = (
            f"DIAGNOSTIC: {n_empty}/{total_cells} (primitive x market) cells had "
            f"EMPTY baskets from demand_source={settings.demand_source}; the demand "
            f"source likely returned no usable data{hint_suffix}"
        )
        log.warning("series_build: %s", diagnostic)
        new_flags.append(diagnostic)

    return {
        "series": built,
        "dropped_series": dropped,
        "flags": state.flags + new_flags,
    }

def _run_mock(
    primitives: list[CategoryPrimitive],
    markets: list[Market],
    today: date,
) -> tuple[list[DemandSeries], list[DroppedSeries]]:
    """Generate synthetic demand data for testing (no network)."""
    import random
    import math

    built: list[DemandSeries] = []
    cutoff = last_complete_month(today)
    
    # We'll generate 240 months (20 years) of data
    for primitive in primitives:
        for market in markets:
            # Deterministic seed for reproducible mock data per (primitive, market)
            seed = sum(ord(c) for c in f"{primitive.id}{market.iso_alpha2}")
            rng = random.Random(seed)
            
            observations: dict[str, float] = {}
            # Start value and drift
            val = rng.uniform(0.2, 0.5)
            trend = rng.uniform(-0.002, 0.005)
            
            # Build back from cutoff
            cur = cutoff
            for i in range(240):
                # Simple random walk + trend + seasonal sine wave
                seasonal = 0.05 * math.sin(2 * math.pi * cur.month / 12)
                noise = rng.uniform(-0.02, 0.02)
                
                obs_val = max(0.01, min(0.99, val + seasonal + noise))
                observations[month_key(cur)] = round(obs_val, 4)
                
                # Walk back
                year, month = (cur.year - 1, 12) if cur.month == 1 else (cur.year, cur.month - 1)
                cur = date(year, month, 1)
                val -= trend

            built.append(
                DemandSeries(
                    primitive_id=primitive.id,
                    market_iso=market.iso_alpha2,
                    observations=observations,
                    source_blend={"mock": 1.0},
                )
            )
            
    return built, []
