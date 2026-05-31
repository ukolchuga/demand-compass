"""Asymmetry scoring stage (SPEC §8.6).

Turns the per-series :class:`~demand_compass.contracts.Forecast` artifacts into a
ranked :class:`~demand_compass.contracts.Ranking` of markets. Each market's raw
forecast metrics (demand slope, convexity, uncertainty, driver robustness) are
computed from the primitive-weighted aggregate of its forecasts; the composite
score is a weighted *sum* of normalized rewards minus an uncertainty penalty,
divided by supply density.

v1 is demand-only: ``supply_density`` is a neutral stub (0.5), so the supply
divisor is constant across markets here — the limitation is labelled downstream
in the report.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from demand_compass.contracts import (
    MarketScore,
    Ranking,
    parse_month_key,
)

if TYPE_CHECKING:
    from demand_compass.config import ScoreWeights, Settings
    from demand_compass.contracts import CompassState, Forecast, IdeaDecomposition

log = logging.getLogger(__name__)

__all__ = [
    "asymmetry_score",
    "composite",
    "convexity",
    "driver_robustness",
    "normalized_uncertainty",
    "slope",
]


# --------------------------------------------------------------------------- #
# Raw forecast metrics                                                        #
# --------------------------------------------------------------------------- #


def slope(values: list[float]) -> float:
    """OLS slope of ``values`` against their index 0..n-1.

    Uses a degree-1 ``numpy.polyfit``. Returns ``0.0`` for fewer than two points
    (slope is undefined / flat).
    """
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    y = np.asarray(values, dtype=float)
    coeffs = np.polyfit(x, y, 1)
    return float(coeffs[0])


def convexity(values: list[float]) -> float:
    """Mean of the discrete second differences of ``values``.

    Positive means accelerating demand (convex), negative means decelerating.
    Returns ``0.0`` for fewer than three points (second difference undefined).
    """
    if len(values) < 3:
        return 0.0
    y = np.asarray(values, dtype=float)
    second_diff = np.diff(y, n=2)
    return float(np.mean(second_diff))


def normalized_uncertainty(p10: list[float], p50: list[float], p90: list[float]) -> float:
    """Mean normalized forecast band width over the horizon.

    Computes the mean of ``(p90 - p10) / max(|p50|, 1e-9)`` across aligned horizon
    steps. Returns ``0.0`` when the p10/p90 bands are unavailable (empty or fully
    misaligned with p50).
    """
    n = min(len(p10), len(p50), len(p90))
    if n == 0:
        return 0.0
    lower = np.asarray(p10[:n], dtype=float)
    mid = np.asarray(p50[:n], dtype=float)
    upper = np.asarray(p90[:n], dtype=float)
    denom = np.maximum(np.abs(mid), 1e-9)
    widths = (upper - lower) / denom
    return float(np.mean(widths))


def driver_robustness(drivers: list[dict]) -> float:
    """Diffuseness of driver attribution: ``1 - HHI`` of normalized abs weights.

    A single dominant driver is fragile (-> ~0); attribution spread evenly across
    many drivers is robust (-> ~1). Returns ``0.0`` for zero or one driver. Driver
    weights are read from any of several keys (``weight``/``attribution``/
    ``score``/``importance``/``contribution``) and taken in absolute value.
    """
    if len(drivers) < 2:
        return 0.0
    weights: list[float] = []
    for d in drivers:
        w = _driver_weight(d)
        weights.append(abs(w))
    total = sum(weights)
    if total <= 0:
        return 0.0
    shares = np.asarray(weights, dtype=float) / total
    hhi = float(np.sum(shares**2))
    return 1.0 - hhi


def composite(
    slope_n: float,
    convex_n: float,
    robustness: float,
    uncertainty: float,
    supply_density: float | None,
    weights: ScoreWeights,
) -> float:
    """Weighted-sum composite asymmetry score, divided by supply density.

    ``base = w_slope*slope_n + w_convexity*convex_n + w_robustness*robustness
    - w_uncertainty*uncertainty``; the result is multiplied by
    ``1 / supply_density**supply_exponent`` (supply density defaults to 0.5 when
    missing or non-positive). This is a weighted SUM minus an uncertainty
    penalty — never a raw product — to avoid sign pathologies.
    """
    base = (
        weights.w_slope * slope_n
        + weights.w_convexity * convex_n
        + weights.w_robustness * robustness
        - weights.w_uncertainty * uncertainty
    )
    sd = supply_density if (supply_density and supply_density > 0) else 0.5
    return float(base * (1.0 / sd**weights.supply_exponent))


# --------------------------------------------------------------------------- #
# Node                                                                        #
# --------------------------------------------------------------------------- #


async def asymmetry_score(state: CompassState, *, settings: Settings) -> dict[str, Any]:
    """Score and rank markets from the per-series forecasts (SPEC §8.6).

    Forecasts are grouped by market (``series_ref`` = ``"{primitive_id}::{market_iso}"``).
    Within each market, the p10/p50/p90 series are aligned by horizon STEP index
    (the position in each forecast's chronologically sorted dates) and combined
    into a primitive-weighted mean per step, using the primitive weights from
    ``state.decomposition``. Driver attributions are merged across primitives,
    each scaled by its primitive weight, for the robustness metric.

    Raw metrics (slope, convexity, uncertainty, driver robustness) are stored on
    each :class:`MarketScore`. The composite uses min-max normalized slope and
    convexity across markets (neutral 1.0 when there is a single market or all
    values are equal); robustness and uncertainty enter raw. Markets are ranked
    by composite score descending.

    Returns ``{"ranking": Ranking}``.
    """
    weight_by_primitive = _primitive_weights(state.decomposition)

    # Group forecasts by market_iso (split series_ref on "::").
    by_market: dict[str, list[Forecast]] = {}
    for fc in state.forecasts:
        primitive_id, market_iso = _split_series_ref(fc.series_ref)
        by_market.setdefault(market_iso, []).append(fc)

    raw_metrics: dict[str, dict[str, Any]] = {}
    for market_iso, forecasts in by_market.items():
        p10, p50, p90 = _aggregate_quantiles(forecasts, weight_by_primitive)
        merged_drivers = _merge_drivers(forecasts, weight_by_primitive)
        raw_metrics[market_iso] = {
            "demand_slope": slope(p50),
            "demand_convexity": convexity(p50),
            "uncertainty": normalized_uncertainty(p10, p50, p90),
            "driver_robustness": driver_robustness(merged_drivers),
            "supply_density": state.supply.get(market_iso),
        }

    # Across-market min-max normalization for slope and convexity.
    slope_norm = _minmax_normalize({m: r["demand_slope"] for m, r in raw_metrics.items()})
    convex_norm = _minmax_normalize({m: r["demand_convexity"] for m, r in raw_metrics.items()})

    scores: list[MarketScore] = []
    for market_iso, r in raw_metrics.items():
        composite_score = composite(
            slope_norm[market_iso],
            convex_norm[market_iso],
            r["driver_robustness"],
            r["uncertainty"],
            r["supply_density"],
            settings.score_weights,
        )
        scores.append(
            MarketScore(
                idea_id=state.idea_id,
                market_iso=market_iso,
                demand_slope=r["demand_slope"],
                demand_convexity=r["demand_convexity"],
                uncertainty=r["uncertainty"],
                driver_robustness=r["driver_robustness"],
                supply_density=r["supply_density"],
                composite_score=composite_score,
            )
        )

    scores.sort(key=lambda s: s.composite_score, reverse=True)
    ranking = Ranking(
        idea_id=state.idea_id,
        ranked=scores,
        generated_at=datetime.now(UTC),
    )
    log.info(
        "asymmetry_score: ranked %d market(s) from %d forecast(s)",
        len(scores),
        len(state.forecasts),
    )
    return {"ranking": ranking}


# --------------------------------------------------------------------------- #
# Internal helpers                                                            #
# --------------------------------------------------------------------------- #


def _split_series_ref(series_ref: str) -> tuple[str, str]:
    """Split ``"{primitive_id}::{market_iso}"`` into its two parts.

    Falls back gracefully when the separator is absent (primitive id empty).
    """
    primitive_id, sep, market_iso = series_ref.partition("::")
    if not sep:
        return "", series_ref
    return primitive_id, market_iso


def _primitive_weights(decomposition: IdeaDecomposition | None) -> dict[str, float]:
    """Map primitive id -> weight from the decomposition (empty if absent)."""
    if decomposition is None:
        return {}
    return {p.id: float(p.weight) for p in decomposition.primitives}


def _driver_weight(driver: dict[str, Any]) -> float:
    """Read a driver's attribution weight from any of the known keys (else 0)."""
    for key in ("weight", "attribution", "score", "importance", "contribution"):
        if key in driver:
            try:
                return float(driver[key])
            except (TypeError, ValueError):
                continue
    return 0.0


def _driver_name(driver: dict[str, Any]) -> str:
    """Read a driver's name from any of the known keys (else a fallback label)."""
    for key in ("name", "driver_name", "dataset", "title", "id"):
        val = driver.get(key)
        if val is not None:
            return str(val)
    return "<unknown driver>"


def _sorted_quantile_series(quantiles: dict[str, float]) -> list[float]:
    """Return the values of a date->value map ordered by chronological date.

    Date keys are parsed as first-of-month "YYYY-MM-01"; unparseable keys are
    skipped so a malformed entry never breaks alignment.
    """
    items: list[tuple[Any, float]] = []
    for k, v in quantiles.items():
        try:
            d = parse_month_key(k)
        except (ValueError, TypeError):
            continue
        items.append((d, float(v)))
    items.sort(key=lambda kv: kv[0])
    return [v for _, v in items]


def _aggregate_quantiles(
    forecasts: list[Forecast],
    weight_by_primitive: dict[str, float],
) -> tuple[list[float], list[float], list[float]]:
    """Aggregate p10/p50/p90 across a market's forecasts by horizon STEP index.

    Each forecast contributes its quantile series ordered by date; series are
    aligned positionally (step 0 = first month, step 1 = second month, ...). For
    each step, the value is the primitive-weighted mean over the forecasts that
    have that step. Primitives missing from the decomposition default to weight
    1.0 so they still contribute. Returns ``(p10, p50, p90)`` value lists.
    """
    per_quantile: dict[str, list[tuple[float, list[float]]]] = {"p10": [], "p50": [], "p90": []}
    for fc in forecasts:
        primitive_id, _ = _split_series_ref(fc.series_ref)
        w = weight_by_primitive.get(primitive_id, 1.0)
        for q in ("p10", "p50", "p90"):
            series_map = fc.quantiles.get(q)
            if not series_map:
                continue
            values = _sorted_quantile_series(series_map)
            if values:
                per_quantile[q].append((w, values))

    return (
        _weighted_mean_by_step(per_quantile["p10"]),
        _weighted_mean_by_step(per_quantile["p50"]),
        _weighted_mean_by_step(per_quantile["p90"]),
    )


def _weighted_mean_by_step(weighted_series: list[tuple[float, list[float]]]) -> list[float]:
    """Primitive-weighted mean per step index over a list of (weight, values).

    The output length is the max series length; at each step only the series that
    extend that far contribute, with their primitive weights. Steps whose total
    weight is non-positive are skipped (truncating the aggregate there).
    """
    if not weighted_series:
        return []
    max_len = max(len(values) for _, values in weighted_series)
    out: list[float] = []
    for step in range(max_len):
        num = 0.0
        denom = 0.0
        for w, values in weighted_series:
            if step < len(values):
                num += w * values[step]
                denom += w
        if denom <= 0:
            break
        out.append(num / denom)
    return out


def _merge_drivers(
    forecasts: list[Forecast],
    weight_by_primitive: dict[str, float],
) -> list[dict[str, Any]]:
    """Merge driver attributions across a market's forecasts, weighted by primitive.

    Each driver's absolute attribution is scaled by its primitive weight and
    accumulated by driver name; the result is one ``{"name", "weight"}`` dict per
    distinct driver. Primitives absent from the decomposition default to weight
    1.0.
    """
    accum: dict[str, float] = {}
    for fc in forecasts:
        primitive_id, _ = _split_series_ref(fc.series_ref)
        w = weight_by_primitive.get(primitive_id, 1.0)
        for driver in fc.drivers:
            name = _driver_name(driver)
            accum[name] = accum.get(name, 0.0) + w * abs(_driver_weight(driver))
    return [{"name": name, "weight": weight} for name, weight in accum.items()]


def _minmax_normalize(values: dict[str, float]) -> dict[str, float]:
    """Min-max normalize a market->value map to [0, 1].

    Returns neutral 1.0 for every market when there is a single market or all
    values are equal (no spread to normalize against), matching the contract's
    "neutral when all equal / single market" rule.
    """
    if not values:
        return {}
    nums = list(values.values())
    lo, hi = min(nums), max(nums)
    if len(values) < 2 or hi - lo <= 1e-12:
        return {m: 1.0 for m in values}
    span = hi - lo
    return {m: (v - lo) / span for m, v in values.items()}
