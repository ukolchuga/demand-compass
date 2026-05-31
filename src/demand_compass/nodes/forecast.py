"""Forecast stage (SPEC §8.4/§9) — submit each demand series to Sybilion.

This node turns every gapless monthly :class:`~demand_compass.contracts.DemandSeries`
into a parsed :class:`~demand_compass.contracts.Forecast` by going through Sybilion's
async forecast pipeline (submit -> poll -> fetch ``forecast.json``).

Cost discipline is central here:

* A **budget guard** runs *first*: the run is aborted (no spend) if the estimated
  credit cost exceeds the configured ceiling.
* Each payload is validated **locally** (free) before any submit; invalid series are
  skipped and flagged rather than spent on.
* HTTP 402 (:class:`~demand_compass.exceptions.InsufficientCreditsError`) propagates
  immediately with the top-up link and is **never** retried.

``forecast.json``'s internal schema is undocumented, so
:func:`parse_forecast_artifact` is deliberately adaptive (see its docstring).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any

from demand_compass import catalog
from demand_compass.clients.sybilion import (
    SybilionClient,
    build_forecast_payload,
    validate_forecast_data,
)
from demand_compass.contracts import (
    CompassState,
    DemandSeries,
    Forecast,
    IdeaDecomposition,
    Market,
    month_key,
    parse_month_key,
)
from demand_compass.exceptions import (
    BudgetExceededError,
    ForecastArtifactSchemaError,
    ForecastJobError,
    ForecastValidationError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

    from demand_compass.config import Settings

log = logging.getLogger(__name__)

# Adaptive parser key tables (forecast.json schema is undocumented). ---------- #

# Top-level (and one-level-nested) keys whose value may hold the point series.
_POINT_KEYS: tuple[str, ...] = (
    "point",
    "forecast",
    "point_forecast",
    "mean",
    "values",
    "prediction",
    "p50",
    "median",
)

# Containers that may hold a quantile mapping.
_QUANTILE_CONTAINER_KEYS: tuple[str, ...] = ("quantiles", "intervals", "percentiles")

# Subkey aliases -> canonical quantile name.
_QUANTILE_ALIASES: dict[str, str] = {
    "p05": "p05",
    "5": "p05",
    "05": "p05",
    "0.05": "p05",
    "q05": "p05",
    "p10": "p10",
    "10": "p10",
    "0.1": "p10",
    "q10": "p10",
    "lower": "p10",
    "p50": "p50",
    "50": "p50",
    "0.5": "p50",
    "q50": "p50",
    "median": "p50",
    "p90": "p90",
    "90": "p90",
    "0.9": "p90",
    "q90": "p90",
    "upper": "p90",
    "p95": "p95",
    "95": "p95",
    "0.95": "p95",
    "q95": "p95",
}

# Containers that may hold driver attributions.
_DRIVER_KEYS: tuple[str, ...] = (
    "drivers",
    "attributions",
    "attribution",
    "driver_attribution",
    "external_signals",
    "signals",
    "explanations",
)

# Aliases for a driver's display name / its weight.
_DRIVER_NAME_KEYS: tuple[str, ...] = ("name", "driver_name", "dataset", "title", "id")
_DRIVER_WEIGHT_KEYS: tuple[str, ...] = (
    "attribution",
    "score",
    "weight",
    "importance",
    "contribution",
)


# --------------------------------------------------------------------------- #
# Pure helpers                                                                 #
# --------------------------------------------------------------------------- #


def estimate_credits(n_series: int, credits_per_job: int) -> int:
    """Estimated credit cost of forecasting ``n_series`` series (one job each)."""
    return n_series * credits_per_job


# Human description of the demand series' data source, for the Sybilion metadata.
_SOURCE_LABELS: dict[str, str] = {
    "dataforseo": "DataForSEO monthly Google search volume",
    "google_trends": "normalized Google Trends search interest",
}


def metadata_for_series(
    series: DemandSeries,
    decomposition: IdeaDecomposition,
    market: Market,
    *,
    source_label: str = "monthly search demand",
) -> tuple[str, str, list[str]]:
    """Build ``(title, description, keywords)`` metadata for a series submission.

    Sybilion uses this metadata to select explanatory *drivers*, so it is written to
    anchor that search semantically (the Sybilion docs note richer detail improves
    driver relevance):

    * ``title`` (>= 20 chars): the category's demand in the market.
    * ``keywords`` (<= 20): the **category label first** (the strongest semantic
      anchor) followed by the seed search terms, de-duplicated.
    * ``description`` (<= 2048): names the app-market category, the market, what the
      series measures, the actual data source (``source_label``), the broader app
      idea, and explicitly asks for demand drivers — so Sybilion anchors on the
      consumer/economic domain rather than spuriously-correlated macro series.
    """
    primitive = _primitive_for(decomposition, series.primitive_id)
    label = primitive.label if primitive is not None else series.primitive_id
    seed = list(primitive.seed_keywords) if primitive is not None else []
    driver_kw = list(primitive.driver_keywords) if primitive is not None else []

    title = f"{label} app-market demand in {market.label}"
    if len(title) < 20:
        title = f"{title} (monthly demand index)"
    if len(title) < 20:  # pragma: no cover - defensive for pathological labels
        title = title.ljust(20, ".")

    # Sybilion anchors its driver search on these keywords, so prefer the domain /
    # economic "driver-hint" terms (driver_keywords) over the literal search terms
    # (seed_keywords) — an A/B/C live test showed driver-hint keywords surface
    # relevant datasets that the raw search terms do not. Fall back to seed terms
    # when the decomposition carried no driver_keywords.
    anchor_terms = driver_kw if driver_kw else seed
    keywords: list[str] = []
    seen: set[str] = set()
    for kw in [label, *anchor_terms]:
        cleaned = kw.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            keywords.append(cleaned)
    keywords = keywords[:20]

    basket = ", ".join(seed) if seed else label
    idea = (decomposition.raw_text or "").strip()
    description = (
        f"Monthly demand momentum for the '{label}' app-market category in "
        f"{market.label} ({market.iso_alpha2}), derived from {source_label} for the "
        f"keyword basket [{basket}]. Values are a relative 0-1 index of consumer "
        f"interest and adoption momentum for {label} in this country"
    )
    if idea:
        description += f', as one facet of the app concept: "{idea}"'
    description += (
        f". Identify the macroeconomic, consumer, and sector drivers that best explain "
        f"demand for {label} in {market.label}."
    )
    return title, description[:2048], keywords


def driver_categories_for_series(
    decomposition: IdeaDecomposition, primitive_id: str
) -> list[int]:
    """Validated Sybilion driver category codes for the series' primitive.

    Returns ``[]`` when the primitive is unknown (so the caller can still submit
    with an empty ``categories`` filter rather than failing the run).
    """
    primitive = _primitive_for(decomposition, primitive_id)
    if primitive is None:
        return []
    return catalog.validate_driver_categories(primitive.sybilion_driver_categories)


def parse_forecast_artifact(
    artifact: dict[str, Any], *, series_ref: str, job_id: str, soft_horizon: int
) -> Forecast:
    """Parse Sybilion's ``forecast.json`` into a :class:`Forecast`.

    The **real** Sybilion shape (confirmed against a live job, schema ``version``
    1.1) is nested per forecast month::

        {"data": {"forecast_series": {"2026-05-01": {"forecast": 62.9,
            "quantile_forecast": {"0.05": .., "0.10": .., ..., "0.50": .., ...,
            "0.90": .., "0.95": ..}}, ...}, "forecast_horizon": 6,
            "forecast_start": .., "forecast_end": .., "last_valid_data_index": ..},
         "version": "1.1"}

    so ``point`` comes from each month's ``forecast`` and the band quantiles
    ``p05/p10/p50/p90/p95`` from the ``"0.05"/"0.10"/"0.50"/"0.90"/"0.95"`` levels
    (the 90% band p05/p95 is extracted alongside the 80% band p10/p90 for the fan
    chart; levels Sybilion does not return are simply absent). Drivers are **not** in this artifact —
    they live in ``external_signals.json`` (see :func:`parse_external_signals`) and
    are attached by the node, so ``drivers`` is empty here.

    The parser tries this real shape first, then falls back to a set of generic
    layouts (top-level ``point``/``forecast`` maps and ``quantiles``/``p10/p50/p90``
    containers) for resilience to schema drift. If no point or ``p50`` series can be
    found in any layout, it raises
    :class:`~demand_compass.exceptions.ForecastArtifactSchemaError` carrying the
    artifact's actual top-level keys (so an unexpected schema is surfaced loudly,
    never silently mis-parsed). The returned ``quantiles`` always has ``p50``.
    """
    native = _parse_native_forecast_series(artifact)
    if native is not None:
        point, quantiles, horizon = native
    else:
        # Generic fallback layouts (resilience to drift).
        point = _find_point_series(artifact)
        quantiles = _find_quantiles(artifact)
        horizon = soft_horizon

    # Reconcile point <-> p50 so we always have both when at least one exists.
    if "p50" not in quantiles and point:
        quantiles["p50"] = dict(point)
    if not point and "p50" in quantiles:
        point = dict(quantiles["p50"])

    if not point and "p50" not in quantiles:
        raise ForecastArtifactSchemaError(list(artifact.keys()))

    return Forecast(
        series_ref=series_ref,
        soft_horizon=horizon,
        point=point,
        quantiles=quantiles,
        drivers=[],
        job_id=job_id,
    )


def parse_external_signals(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse ``external_signals.json`` into a ranked driver-attribution list.

    The real artifact (confirmed against a live job, schema v1.1) is
    ``{"data": {<uuid>: {"driver_name": ..., "importance": {"overall": {"mean": ..}},
    "pearson_correlation": {"overall": {"mean": ..}}, "direction": {...}}}, "version": ...}``
    — ``data`` is ``{}`` when the pipeline used no external drivers. Each driver's
    ``"name"`` comes from ``driver_name`` and its ``"weight"`` from
    ``importance.overall.mean`` (falling back to the correlation when importance is
    absent). Falls back to a generic ``{name: weight}`` / list coercion for other
    shapes. Returns ``[]`` when there are no drivers.
    """
    data = artifact.get("data", artifact) if isinstance(artifact, dict) else artifact
    native = _parse_sybilion_signals(data)
    if native:
        return native
    drivers = _coerce_drivers(data)
    if drivers:
        return drivers
    # Some shapes may key drivers under a sibling list/dict rather than "data".
    return _find_drivers(artifact) if isinstance(artifact, dict) else []


def _nested_overall_mean(obj: Any) -> float | None:
    """Return ``obj["overall"]["mean"]`` as a finite float, else ``None``."""
    if not isinstance(obj, dict):
        return None
    overall = obj.get("overall")
    if isinstance(overall, dict):
        return _coerce_finite_float(overall.get("mean"))
    return None


def _parse_sybilion_signals(data: Any) -> list[dict[str, Any]]:
    """Parse the native Sybilion ``external_signals`` map, or ``[]`` if not that shape.

    The native shape maps a driver id (uuid) to a dict carrying ``driver_name`` and
    nested ``importance``/``pearson_correlation`` (each with an ``overall.mean``).
    The driver weight is ``importance.overall.mean`` (abs), falling back to the
    correlation mean when importance is missing.
    """
    if not isinstance(data, dict) or not data:
        return []
    out: list[dict[str, Any]] = []
    looks_native = False
    for key, value in data.items():
        if not isinstance(value, dict):
            return []  # not the native per-driver shape
        if "driver_name" in value or "importance" in value:
            looks_native = True
        importance = _nested_overall_mean(value.get("importance"))
        correlation = _nested_overall_mean(value.get("pearson_correlation"))
        weight = abs(importance) if importance is not None else (
            abs(correlation) if correlation is not None else 0.0
        )
        item: dict[str, Any] = {
            "name": str(value.get("driver_name", key)),
            "weight": weight,
            "id": str(key),
        }
        if correlation is not None:
            item["correlation"] = correlation
        out.append(item)
    return out if looks_native else []


# --------------------------------------------------------------------------- #
# Node                                                                         #
# --------------------------------------------------------------------------- #


async def forecast(
    state: CompassState,
    *,
    settings: Settings,
    sybilion: Any | None = None,
    cache: Any | None = None,  # noqa: ARG001 - reserved for artifact caching parity
    now: date | None = None,
) -> dict[str, Any]:
    """Forecast every built demand series via Sybilion (SPEC §8.4/§9).

    Steps:

    1. **Budget guard (first, no spend):** if
       ``estimate_credits(len(state.series), settings.credits_per_job)`` exceeds
       ``settings.credit_ceiling``, raise
       :class:`~demand_compass.exceptions.BudgetExceededError`.
    2. **Per series:** build metadata + driver categories, assemble the payload via
       :func:`build_forecast_payload`, then run the **local** validator. If it
       reports problems, skip the submit and append a flag (no spend).
    3. **Submit + poll + fetch** each valid series concurrently, bounded by an
       :class:`asyncio.Semaphore` of ``settings.max_concurrent_forecast_jobs``.
    4. **Parse** each ``forecast.json`` via :func:`parse_forecast_artifact`.

    :class:`~demand_compass.exceptions.InsufficientCreditsError` propagates
    (surfacing the top-up link, never retried). A single-series
    :class:`~demand_compass.exceptions.ForecastJobError` /
    :class:`~demand_compass.exceptions.ForecastArtifactSchemaError` flags and skips
    just that series. The ``sybilion`` client is constructed from ``settings`` when
    ``None``; an injected client is used directly (and not closed).

    Returns ``{"forecasts": [...], "flags": state.flags + [...]}``.
    """
    flags: list[str] = []

    # 1) Budget guard FIRST — abort before any submit/spend.
    n_jobs = len(state.series)
    estimated = estimate_credits(n_jobs, settings.credits_per_job)
    log.info(
        "forecast: %d series -> est. %d credits (ceiling %d)",
        n_jobs,
        estimated,
        settings.credit_ceiling,
    )
    if estimated > settings.credit_ceiling:
        log.warning(
            "forecast: budget exceeded — est. %d > ceiling %d; aborting before spend",
            estimated,
            settings.credit_ceiling,
        )
        raise BudgetExceededError(estimated, settings.credit_ceiling, n_jobs)

    if n_jobs == 0:
        log.info("forecast: no series to forecast")
        return {"forecasts": [], "flags": state.flags + flags}

    decomposition = state.decomposition
    if decomposition is None:
        # No primitives to attribute metadata/categories to — nothing to forecast.
        flags.append("forecast: skipped — no decomposition available")
        return {"forecasts": [], "flags": state.flags + flags}

    markets_by_iso: dict[str, Market] = {m.iso_alpha2: m for m in state.markets}
    source_label = _SOURCE_LABELS.get(settings.demand_source, "monthly search demand")

    # 2) Build + locally validate each payload; collect the submittable jobs.
    jobs: list[_ForecastJob] = []
    for series in state.series:
        market = markets_by_iso.get(series.market_iso)
        series_ref = f"{series.primitive_id}::{series.market_iso}"

        if market is None:
            flags.append(
                f"forecast: skipped {series_ref} — market "
                f"{series.market_iso!r} not in resolved markets (no spend)"
            )
            continue

        title, description, keywords = metadata_for_series(
            series, decomposition, market, source_label=source_label
        )
        categories = driver_categories_for_series(decomposition, series.primitive_id)
        try:
            regions = [catalog.region_code_for(series.market_iso)]
        except KeyError:
            flags.append(
                f"forecast: skipped {series_ref} — no Sybilion region code for "
                f"{series.market_iso!r} (no spend)"
            )
            continue

        payload = build_forecast_payload(
            series,
            title=title,
            description=description,
            keywords=keywords,
            regions=regions,
            categories=categories,
            settings=settings,
        )
        problems = validate_forecast_data(
            payload, min_points=settings.min_series_points, now=now
        )
        if problems:
            detail = "; ".join(
                f"{p.get('field')}: {p.get('message')}" for p in problems
            )
            flags.append(
                f"forecast: skipped {series_ref} — failed local validation "
                f"(no spend): {detail}"
            )
            continue

        jobs.append(
            _ForecastJob(
                primitive_id=series.primitive_id,
                market_iso=series.market_iso,
                series_ref=series_ref,
                payload=payload,
            )
        )

    n_skipped = n_jobs - len(jobs)
    log.info(
        "forecast: %d submittable job(s), %d skipped before spend",
        len(jobs),
        n_skipped,
    )

    if not jobs:
        return {"forecasts": [], "flags": state.flags + flags}

    # 3) + 4) Submit/poll/fetch/parse under a concurrency cap.
    if settings.demand_source == "mock" or not settings.sybilion_api_key:
        log.info("forecast: running in MOCK mode (simulating Sybilion)")
        await asyncio.sleep(2) # Artificial delay for "feel"
        forecasts = _run_mock_forecasts(jobs, settings)
        return {"forecasts": forecasts, "flags": state.flags + flags}

    semaphore = asyncio.Semaphore(max(1, settings.max_concurrent_forecast_jobs))

    if sybilion is not None:
        results = await _run_jobs(jobs, sybilion, settings, semaphore)
    else:
        async with SybilionClient(
            api_key=settings.sybilion_api_key, base_url=settings.sybilion_base_url
        ) as owned_client:
            results = await _run_jobs(jobs, owned_client, settings, semaphore)

    forecasts: list[Forecast] = []
    for outcome in results:
        # InsufficientCreditsError already propagated out of _run_jobs (no retry).
        if outcome.forecast is not None:
            forecasts.append(outcome.forecast)
        if outcome.flag is not None:
            flags.append(outcome.flag)

    return {"forecasts": forecasts, "flags": state.flags + flags}


# --------------------------------------------------------------------------- #
# Internal job orchestration                                                   #
# --------------------------------------------------------------------------- #


class _ForecastJob:
    """A validated, submittable forecast job (one per demand series)."""

    __slots__ = ("market_iso", "payload", "primitive_id", "series_ref")

    def __init__(
        self,
        *,
        primitive_id: str,
        market_iso: str,
        series_ref: str,
        payload: dict[str, Any],
    ) -> None:
        self.primitive_id = primitive_id
        self.market_iso = market_iso
        self.series_ref = series_ref
        self.payload = payload


class _JobOutcome:
    """Result of one job: either a parsed forecast or a skip flag."""

    __slots__ = ("flag", "forecast")

    def __init__(
        self, *, forecast: Forecast | None = None, flag: str | None = None
    ) -> None:
        self.forecast = forecast
        self.flag = flag


async def _run_jobs(
    jobs: list[_ForecastJob],
    client: Any,
    settings: Settings,
    semaphore: asyncio.Semaphore,
) -> list[_JobOutcome]:
    """Run every job concurrently under ``semaphore``; gather the outcomes.

    ``InsufficientCreditsError`` propagates (never retried). Per-series
    ``ForecastJobError`` / ``ForecastArtifactSchemaError`` are turned into skip
    flags so a single bad series cannot sink the whole run.
    """
    coros = [_run_single_job(job, client, settings, semaphore) for job in jobs]
    return await asyncio.gather(*coros)


async def _run_single_job(
    job: _ForecastJob,
    client: Any,
    settings: Settings,
    semaphore: asyncio.Semaphore,
) -> _JobOutcome:
    """Submit -> poll -> fetch -> parse one series, bounded by ``semaphore``."""
    async with semaphore:
        try:
            log.info("forecast: submitting %s", job.series_ref)
            submitted = await client.submit_forecast(job.payload)
            await client.poll_until_complete(
                submitted.job_id,
                backoff=settings.poll_backoff_seconds,
                timeout=settings.poll_timeout_seconds,
            )
            artifact = await client.get_forecast_artifact(
                submitted.job_id, "forecast.json"
            )
            forecast_obj = parse_forecast_artifact(
                artifact,
                series_ref=job.series_ref,
                job_id=submitted.job_id,
                soft_horizon=settings.soft_horizon,
            )
            # Driver attribution lives in a separate artifact (forecast.json carries
            # none). Best-effort: a missing/empty external_signals.json just means no
            # drivers and must never sink an otherwise-successful forecast.
            try:
                signals = await client.get_forecast_artifact(
                    submitted.job_id, "external_signals.json"
                )
                forecast_obj.drivers = parse_external_signals(signals)
            except Exception:  # noqa: BLE001 — best-effort enrichment only
                forecast_obj.drivers = []
        except ForecastArtifactSchemaError as exc:
            # ForecastArtifactSchemaError is a subclass of ForecastJobError; flag+skip.
            log.warning(
                "forecast: dropped %s — unparseable forecast.json (keys=%s)",
                job.series_ref,
                exc.top_level_keys,
            )
            return _JobOutcome(
                flag=(
                    f"forecast: dropped {job.series_ref} — unparseable forecast.json "
                    f"(top-level keys = {exc.top_level_keys})"
                )
            )
        except ForecastJobError as exc:
            log.warning("forecast: dropped %s — job error: %s", job.series_ref, exc)
            return _JobOutcome(
                flag=f"forecast: dropped {job.series_ref} — job error: {exc}"
            )
        except ForecastValidationError as exc:
            # Server-side 422 (e.g. too-intermittent series). Not billed, so drop this
            # one series and keep going rather than aborting the whole run.
            log.warning(
                "forecast: dropped %s — Sybilion rejected the payload: %s",
                job.series_ref,
                exc,
            )
            return _JobOutcome(
                flag=(
                    f"forecast: dropped {job.series_ref} — Sybilion rejected the payload "
                    f"(no spend): {exc}"
                )
            )
        # InsufficientCreditsError (and any other CompassError) intentionally
        # propagates out of this coroutine and aborts the gather — no retry.
        log.info(
            "forecast: completed %s (job_id=%s, %d driver(s))",
            job.series_ref,
            submitted.job_id,
            len(forecast_obj.drivers),
        )
        return _JobOutcome(forecast=forecast_obj)


# --------------------------------------------------------------------------- #
# Adaptive parsing internals                                                   #
# --------------------------------------------------------------------------- #


def _primitive_for(decomposition: IdeaDecomposition, primitive_id: str):  # type: ignore[no-untyped-def]
    """Return the primitive with ``id == primitive_id`` (or ``None``)."""
    for primitive in decomposition.primitives:
        if primitive.id == primitive_id:
            return primitive
    return None


def _coerce_date_value_map(value: Any) -> dict[str, float]:
    """Coerce a candidate ``date -> number`` mapping into a clean ``{YYYY-MM-01: float}``.

    Non-mapping inputs yield ``{}``. Keys that do not parse as a first-of-month date
    are kept verbatim only if already string; otherwise the raw key is stringified.
    Values that are not finite numbers are skipped. The result is chronologically
    ordered when every key parses as a month.
    """
    if not isinstance(value, dict):
        return {}

    parsed: list[tuple[str, float]] = []
    for raw_key, raw_val in value.items():
        coerced_val = _coerce_finite_float(raw_val)
        if coerced_val is None:
            continue
        parsed.append((_coerce_month_key(raw_key), coerced_val))

    # Chronological order if all keys are first-of-month; otherwise insertion order.
    with contextlib.suppress(ValueError):
        parsed.sort(key=lambda kv: parse_month_key(kv[0]))

    out: dict[str, float] = {}
    for key, val in parsed:
        out[key] = val
    return out


def _coerce_month_key(raw_key: Any) -> str:
    """Coerce ``raw_key`` to ``YYYY-MM-01`` when parseable, else its string form."""
    key = str(raw_key)
    try:
        return month_key(parse_month_key(key))
    except ValueError:
        # Try a full ISO date that is not first-of-month, e.g. "2025-04-15".
        try:
            parsed = datetime.strptime(key[:10], "%Y-%m-%d").date()  # noqa: DTZ007
        except (ValueError, TypeError):
            return key
        return month_key(parsed)


def _coerce_finite_float(raw: Any) -> float | None:
    """Return ``float(raw)`` if it is a finite number, else ``None``."""
    if isinstance(raw, bool):  # bool is an int subclass — never a forecast value
        return None
    if not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


# Real Sybilion forecast.json (schema version 1.1) quantile-level aliases. The 90%
# band (p05/p95) is extracted alongside the 80% band (p10/p90) for the fan chart.
_NATIVE_QUANTILE_LEVELS: dict[str, tuple[str, ...]] = {
    "p05": ("0.05", "5"),
    "p10": ("0.10", "0.1", "10"),
    "p50": ("0.50", "0.5", "50"),
    "p90": ("0.90", "0.9", "90"),
    "p95": ("0.95", "95"),
}


def _sorted_month_map(series: dict[str, float]) -> dict[str, float]:
    """Return ``series`` chronologically ordered when all keys are first-of-month."""
    try:
        items = sorted(series.items(), key=lambda kv: parse_month_key(kv[0]))
    except ValueError:
        return dict(series)
    return dict(items)


def _parse_native_forecast_series(
    artifact: dict[str, Any],
) -> tuple[dict[str, float], dict[str, dict[str, float]], int] | None:
    """Parse the real nested ``data.forecast_series`` shape, or ``None`` if absent.

    Returns ``(point, quantiles, horizon)`` when the artifact matches the native
    Sybilion layout — a ``forecast_series`` map of ``date -> {forecast,
    quantile_forecast}`` (under ``data`` or at top level) — else ``None`` so the
    caller falls back to the generic layouts. ``point`` is each month's
    ``forecast``; ``quantiles`` takes p05/p10/p50/p90/p95 from the
    ``"0.05"/"0.10"/"0.50"/"0.90"/"0.95"`` levels (the 80% and 90% bands for the
    fan chart; absent levels are simply omitted); ``horizon`` is
    ``forecast_horizon`` (or the point count).
    """
    data = artifact.get("data")
    container = data if isinstance(data, dict) else artifact
    series = container.get("forecast_series") if isinstance(container, dict) else None
    if not isinstance(series, dict) or not series:
        return None

    point: dict[str, float] = {}
    quantiles: dict[str, dict[str, float]] = {
        canonical: {} for canonical in _NATIVE_QUANTILE_LEVELS
    }
    for raw_date, entry in series.items():
        if not isinstance(entry, dict):
            continue
        mk = _coerce_month_key(raw_date)
        fval = _coerce_finite_float(entry.get("forecast"))
        if fval is not None:
            point[mk] = fval
        qf = entry.get("quantile_forecast")
        if isinstance(qf, dict):
            for canonical, levels in _NATIVE_QUANTILE_LEVELS.items():
                level_val = _coerce_finite_float(_first_present(qf, levels, default=None))
                if level_val is not None:
                    quantiles[canonical][mk] = level_val

    if not point and not quantiles["p50"]:
        return None

    point = _sorted_month_map(point)
    non_empty = {k: _sorted_month_map(v) for k, v in quantiles.items() if v}
    horizon = container.get("forecast_horizon")
    horizon_int = int(horizon) if isinstance(horizon, (int, float)) and horizon else len(point)
    return point, non_empty, horizon_int


def _find_point_series(artifact: dict[str, Any]) -> dict[str, float]:
    """Locate the point series among the candidate top-level / nested keys."""
    # Top level.
    for key in _POINT_KEYS:
        if key in artifact:
            series = _coerce_date_value_map(artifact[key])
            if series:
                return series
    # One level of nesting (e.g. forecast.point), for any dict-valued top key.
    for top_val in artifact.values():
        if not isinstance(top_val, dict):
            continue
        for key in _POINT_KEYS:
            if key in top_val:
                series = _coerce_date_value_map(top_val[key])
                if series:
                    return series
    return {}


def _find_quantiles(artifact: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Locate and normalize quantile series into ``{p10/p50/p90: {date: val}}``."""
    quantiles: dict[str, dict[str, float]] = {}

    # Dedicated container dicts.
    for container_key in _QUANTILE_CONTAINER_KEYS:
        container = artifact.get(container_key)
        if isinstance(container, dict):
            _merge_quantile_dict(container, quantiles)

    # Top-level p10/p50/p90 (and their aliases).
    _merge_quantile_dict(artifact, quantiles, only_canonical=True)

    return quantiles


def _merge_quantile_dict(
    source: Mapping[str, Any],
    out: dict[str, dict[str, float]],
    *,
    only_canonical: bool = False,
) -> None:
    """Merge alias-keyed quantile series from ``source`` into ``out``.

    When ``only_canonical`` is set, only keys whose alias maps to a quantile are
    considered (used for scanning the artifact's top level without consuming
    unrelated keys); existing canonical entries are not overwritten.
    """
    for raw_key, value in source.items():
        canonical = _QUANTILE_ALIASES.get(str(raw_key).strip().lower())
        if canonical is None:
            continue
        if only_canonical and canonical in out:
            continue
        series = _coerce_date_value_map(value)
        if series and canonical not in out:
            out[canonical] = series


def _find_drivers(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    """Coerce any driver-attribution container into a ``list[dict]``.

    Each output item carries a ``"name"`` (from ``name | driver_name | dataset |
    title | id``) and a non-negative ``"weight"`` (abs of ``attribution | score |
    weight | importance | contribution``), while preserving the original fields.
    """
    for key in _DRIVER_KEYS:
        if key not in artifact:
            continue
        container = artifact[key]
        coerced = _coerce_drivers(container)
        if coerced:
            return coerced
    return []


def _coerce_drivers(container: Any) -> list[dict[str, Any]]:
    """Normalize a dict-of-weights or list-of-dicts driver container."""
    items: list[dict[str, Any]] = []

    if isinstance(container, dict):
        for raw_name, raw_weight in container.items():
            weight = _coerce_finite_float(raw_weight)
            item: dict[str, Any] = {"name": str(raw_name)}
            if weight is not None:
                item["weight"] = abs(weight)
            items.append(item)
        return items

    if isinstance(container, list):
        for entry in container:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)  # preserve originals
            item["name"] = str(_first_present(entry, _DRIVER_NAME_KEYS, default=""))
            weight_raw = _first_present(entry, _DRIVER_WEIGHT_KEYS, default=None)
            weight = _coerce_finite_float(weight_raw)
            if weight is not None:
                item["weight"] = abs(weight)
            items.append(item)
        return items

    return []


def _first_present(source: Mapping[str, Any], keys: tuple[str, ...], *, default: Any) -> Any:
    """Return ``source[k]`` for the first ``k`` in ``keys`` present, else ``default``."""
    for key in keys:
        if key in source:
            return source[key]
    return default

def _run_mock_forecasts(jobs: list[_ForecastJob], settings: Settings) -> list[Forecast]:
    """Generate synthetic forecasts for testing/demo purposes."""
    import random
    from demand_compass.contracts import next_month
    
    forecasts: list[Forecast] = []
    for job in jobs:
        # Get the last date from the input observations
        obs = job.payload["timeseries"]
        last_date_str = max(obs.keys())
        last_date = parse_month_key(last_date_str)
        
        # Generate 6 months of forecast
        point: dict[str, float] = {}
        quantiles: dict[str, dict[str, float]] = {
            "p05": {}, "p10": {}, "p50": {}, "p90": {}, "p95": {}
        }
        
        # Deterministic seed for this job
        seed = sum(ord(c) for c in job.series_ref)
        rng = random.Random(seed)
        
        # Trend and volatility for the mock forecast
        last_val = obs[last_date_str]
        trend = rng.uniform(-0.02, 0.05)
        volatility = rng.uniform(0.01, 0.05)
        
        cur = last_date
        for i in range(1, settings.soft_horizon + 1):
            cur = next_month(cur)
            mk = month_key(cur)
            
            # Simulated point (random walk with trend)
            val = max(0.01, min(0.99, last_val + trend * i + rng.uniform(-volatility, volatility)))
            point[mk] = round(val, 4)
            quantiles["p50"][mk] = round(val, 4)
            
            # Simulated bands (widening over time)
            spread = volatility * math.sqrt(i)
            quantiles["p10"][mk] = round(max(0.01, val - spread), 4)
            quantiles["p90"][mk] = round(min(0.99, val + spread), 4)
            quantiles["p05"][mk] = round(max(0.01, val - 1.5 * spread), 4)
            quantiles["p95"][mk] = round(min(0.99, val + 1.5 * spread), 4)

        forecasts.append(
            Forecast(
                series_ref=job.series_ref,
                soft_horizon=settings.soft_horizon,
                point=point,
                quantiles=quantiles,
                drivers=[
                    {"name": "Consumer Digital Adoption", "weight": 0.85},
                    {"name": "Mobile Infrastructure Growth", "weight": 0.65},
                    {"name": "Macroeconomic Stability", "weight": 0.45},
                ],
                job_id=f"mock-{job.series_ref}",
            )
        )
    return forecasts
