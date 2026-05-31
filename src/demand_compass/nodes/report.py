"""Report stage (SPEC §8.7): turn the scored ranking into JSON + Markdown.

The report node consumes the final :class:`CompassState` (a populated
:class:`~demand_compass.contracts.Ranking` plus the per-series
:class:`~demand_compass.contracts.Forecast` objects) and emits two artifacts:

* ``report_json`` — a structured, machine-readable summary (idea metadata,
  the v1 demand-only limitation, one entry per ranked market with its verdict,
  raw metrics, p50 trajectory, p10/p90 bands, top drivers, rationale and flags,
  plus dropped series and global flags), and
* ``report_md`` — a readable GitHub-flavoured Markdown rendering of the same.

This stage is pure: it performs no network I/O, so it takes only ``settings``
as an injected dependency.  v1 ranks demand-only (supply is a neutral stub) and
every report prominently labels that limitation (SPEC §8.5/§8.7, §12).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import TYPE_CHECKING, Any

from demand_compass.contracts import (
    CompassState,
    DemandSeries,
    Forecast,
    IdeaDecomposition,
    MarketScore,
    parse_month_key,
)

if TYPE_CHECKING:
    from demand_compass.config import Settings

log = logging.getLogger(__name__)

__all__ = [
    "LIMITATION_NOTE",
    "build_report_json",
    "render_markdown",
    "report",
    "verdict_for",
]

#: The v1 demand-only limitation string every report must surface (SPEC §8.5/§8.7).
LIMITATION_NOTE = "v1 demand-only: supply stubbed at neutral 0.5"

#: How many drivers to surface per market in the report.
_TOP_DRIVERS_LIMIT = 5


# --------------------------------------------------------------------------- #
# Node                                                                        #
# --------------------------------------------------------------------------- #


async def report(state: CompassState, *, settings: Settings) -> dict[str, Any]:
    """Build the JSON + Markdown report for a scored idea (SPEC §8.7).

    Pure node: assembles :func:`build_report_json` from ``state`` and renders it
    via :func:`render_markdown`. Flags are passed through unchanged (this stage
    only reads existing flags; it never drops them).

    Args:
        state: The pipeline state after scoring (expects ``state.ranking`` set).
        settings: Process-wide settings (verdict thresholds live here).

    Returns:
        Partial state update with ``report_json``, ``report_md`` and ``flags``.
    """
    report_json = build_report_json(state, settings)
    report_md = render_markdown(report_json)

    markets = report_json.get("markets", [])
    verdicts = Counter(str(m.get("verdict", "?")) for m in markets)
    verdict_summary = (
        ", ".join(f"{verdict}={count}" for verdict, count in sorted(verdicts.items()))
        or "none"
    )
    log.info(
        "report: %d market(s) — verdicts: %s",
        len(markets),
        verdict_summary,
    )

    return {"report_json": report_json, "report_md": report_md, "flags": state.flags}


# --------------------------------------------------------------------------- #
# Verdict logic (SPEC §8.7)                                                    #
# --------------------------------------------------------------------------- #


def verdict_for(score: MarketScore, settings: Settings) -> tuple[str, str]:
    """Map a market's score onto an ``enter``/``wait``/``skip`` verdict.

    Logic (SPEC §8.7):

    * **enter** if ``composite_score >= enter_min_composite`` and
      ``demand_slope > 0`` and ``uncertainty <= max_uncertainty_for_enter``.
    * **wait** if it clears the wait bar with rising demand, or demand is rising
      but the band is too wide to commit (a downgraded "enter").
    * **skip** otherwise (flat/declining demand, or a composite below the wait
      bar).

    The rationale references the slope sign, the uncertainty band width and the
    driver robustness (a single dominant driver is fragile).

    Args:
        score: The market's asymmetry score.
        settings: Process-wide settings (``verdict_thresholds``).

    Returns:
        ``(verdict, rationale)`` where ``verdict`` is one of
        ``"enter" | "wait" | "skip"``.
    """
    t = settings.verdict_thresholds
    rising = score.demand_slope > 0
    band_ok = score.uncertainty <= t.max_uncertainty_for_enter

    if score.composite_score >= t.enter_min_composite and rising and band_ok:
        verdict = "enter"
    elif (score.composite_score >= t.wait_min_composite and rising) or (
        rising and not band_ok
    ):
        verdict = "wait"
    else:
        verdict = "skip"

    rationale = _build_rationale(verdict, score, t.max_uncertainty_for_enter)
    return verdict, rationale


def _build_rationale(
    verdict: str,
    score: MarketScore,
    max_uncertainty_for_enter: float,
) -> str:
    """Compose a one-line, human-readable rationale for a verdict."""
    if score.demand_slope > 0:
        trend = "rising demand"
    elif score.demand_slope < 0:
        trend = "declining demand"
    else:
        trend = "flat demand"

    if score.uncertainty > max_uncertainty_for_enter:
        band = f"wide uncertainty band ({score.uncertainty:.2f})"
    else:
        band = f"contained uncertainty band ({score.uncertainty:.2f})"

    if score.driver_robustness <= 0.0:
        robustness = "fragile single-driver attribution"
    elif score.driver_robustness < 0.5:
        robustness = f"concentrated drivers (robustness {score.driver_robustness:.2f})"
    else:
        robustness = f"diffuse, robust drivers ({score.driver_robustness:.2f})"

    if verdict == "enter":
        lead = f"Enter: composite {score.composite_score:.2f} with {trend}"
    elif verdict == "wait":
        if score.demand_slope > 0 and score.uncertainty > max_uncertainty_for_enter:
            lead = (
                f"Wait: {trend} but {band} — too noisy to commit "
                f"(composite {score.composite_score:.2f})"
            )
        else:
            lead = f"Wait: {trend}, composite {score.composite_score:.2f} below the enter bar"
    else:
        lead = f"Skip: {trend}, composite {score.composite_score:.2f}"

    return f"{lead}; {band}; {robustness}."


# --------------------------------------------------------------------------- #
# JSON report                                                                 #
# --------------------------------------------------------------------------- #


def build_report_json(state: CompassState, settings: Settings) -> dict[str, Any]:
    """Assemble the structured JSON report from the scored pipeline state.

    Args:
        state: The pipeline state after scoring.
        settings: Process-wide settings (verdict thresholds).

    Returns:
        A JSON-serialisable dict with idea metadata, the v1 limitation string,
        one entry per ranked market, dropped series, and the global flags.
    """
    labels = {m.iso_alpha2: m.label for m in state.markets}
    forecasts_by_market = _forecasts_by_market(state.forecasts)
    series_by_market = _series_by_market(state.series)
    weights = _primitive_weights(state.decomposition)

    generated_at = (
        state.ranking.generated_at.isoformat() if state.ranking is not None else None
    )

    markets: list[dict[str, Any]] = []
    ranked = state.ranking.ranked if state.ranking is not None else []
    for score in ranked:
        markets.append(
            _market_entry(
                score=score,
                label=labels.get(score.market_iso, score.market_iso),
                forecasts=forecasts_by_market.get(score.market_iso, []),
                series=series_by_market.get(score.market_iso, []),
                weights=weights,
                settings=settings,
            )
        )

    dropped = [
        {
            "primitive_id": d.primitive_id,
            "market": d.market_iso,
            "reason": d.reason,
            "n_points": d.n_points,
        }
        for d in state.dropped_series
    ]

    return {
        "idea_id": state.idea_id,
        "raw_text": state.raw_text,
        "generated_at": generated_at,
        "limitation": LIMITATION_NOTE,
        "markets": markets,
        "dropped_series": dropped,
        "flags": list(state.flags),
    }


def _market_entry(
    *,
    score: MarketScore,
    label: str,
    forecasts: list[Forecast],
    series: list[DemandSeries],
    weights: dict[str, float],
    settings: Settings,
) -> dict[str, Any]:
    """Build one ranked-market entry for the JSON report."""
    verdict, rationale = verdict_for(score, settings)

    p50 = _aggregate_series(forecasts, "p50", weights)
    p10 = _aggregate_series(forecasts, "p10", weights)
    p90 = _aggregate_series(forecasts, "p90", weights)
    # 90% band (the wider, outer fan) — present only when Sybilion returned p05/p95.
    p05 = _aggregate_series(forecasts, "p05", weights)
    p95 = _aggregate_series(forecasts, "p95", weights)
    # Aggregated INPUT demand history (the actual line that flows into the fan).
    history = _aggregate_history(series, weights, settings.history_months)
    top_drivers = _merge_top_drivers(forecasts, weights)

    flags = _market_flags(score, forecasts)

    return {
        "market": score.market_iso,
        "label": label,
        "verdict": verdict,
        "composite_score": score.composite_score,
        "demand_slope": score.demand_slope,
        "demand_convexity": score.demand_convexity,
        "uncertainty": score.uncertainty,
        "driver_robustness": score.driver_robustness,
        "supply_density": score.supply_density,
        "history": history,
        "p50_trajectory": p50,
        "p10_band": p10,
        "p90_band": p90,
        "p05_band": p05,
        "p95_band": p95,
        "top_drivers": top_drivers,
        "rationale": rationale,
        "flags": flags,
    }


def _market_flags(score: MarketScore, forecasts: list[Forecast]) -> list[str]:
    """Per-market caveats (single-driver fragility, missing forecast data)."""
    flags: list[str] = []
    if not forecasts:
        flags.append("no forecast series available for this market")
    if score.driver_robustness <= 0.0:
        flags.append("single-driver fragility: attribution concentrated in one driver")
    flags.append(LIMITATION_NOTE)
    return flags


# --------------------------------------------------------------------------- #
# Aggregation helpers                                                         #
# --------------------------------------------------------------------------- #


def _forecasts_by_market(forecasts: list[Forecast]) -> dict[str, list[Forecast]]:
    """Group forecasts by their market ISO (``series_ref`` = ``pid::iso``)."""
    grouped: dict[str, list[Forecast]] = {}
    for fc in forecasts:
        iso = _market_iso_of(fc)
        grouped.setdefault(iso, []).append(fc)
    return grouped


def _series_by_market(series: list[DemandSeries]) -> dict[str, list[DemandSeries]]:
    """Group the built INPUT demand series by their ``market_iso``."""
    grouped: dict[str, list[DemandSeries]] = {}
    for s in series:
        grouped.setdefault(s.market_iso, []).append(s)
    return grouped


def _market_iso_of(forecast: Forecast) -> str:
    """Extract the market ISO from a forecast's ``primitive_id::market_iso`` ref."""
    _, _, iso = forecast.series_ref.rpartition("::")
    return iso or forecast.series_ref


def _primitive_id_of(forecast: Forecast) -> str:
    """Extract the primitive id from a forecast's ``primitive_id::market_iso`` ref."""
    pid, sep, _ = forecast.series_ref.rpartition("::")
    return pid if sep else forecast.series_ref


def _primitive_weights(decomposition: IdeaDecomposition | None) -> dict[str, float]:
    """Map ``primitive_id -> weight`` from the decomposition (empty if absent)."""
    if decomposition is None:
        return {}
    return {p.id: p.weight for p in decomposition.primitives}


def _aggregate_series(
    forecasts: list[Forecast],
    quantile: str,
    weights: dict[str, float],
) -> dict[str, float]:
    """Weighted-mean a quantile band across a market's primitive forecasts.

    Series are aligned by month key; for each month the value is the
    primitive-weighted mean over the forecasts that cover that month. Falls back
    to an equal-weight mean when no decomposition weights are available.

    Args:
        forecasts: The forecasts for one market.
        quantile: One of ``"p10" | "p50" | "p90"``.
        weights: ``primitive_id -> weight`` from the decomposition.

    Returns:
        A chronologically-keyed ``{"YYYY-MM-01": value}`` band ({} if empty).
    """
    sums: dict[str, float] = {}
    wsums: dict[str, float] = {}
    for fc in forecasts:
        band = fc.quantiles.get(quantile, {})
        if not band:
            continue
        w = weights.get(_primitive_id_of(fc), 1.0)
        if w <= 0.0:
            w = 1.0
        for month, value in band.items():
            sums[month] = sums.get(month, 0.0) + value * w
            wsums[month] = wsums.get(month, 0.0) + w

    aggregated = {
        month: sums[month] / wsums[month] for month in sums if wsums.get(month, 0.0) > 0
    }
    return _sort_by_month(aggregated)


def _aggregate_history(
    series: list[DemandSeries],
    weights: dict[str, float],
    history_months: int,
) -> dict[str, float]:
    """Weighted-mean a market's INPUT demand history across its primitive series.

    Mirrors :func:`_aggregate_series` but operates over the built
    :class:`~demand_compass.contracts.DemandSeries` (each ``observations`` is a
    gapless ``{YYYY-MM-01: 0..1}`` map) rather than over forecast bands: each
    month's value is the primitive-weighted mean over the series that cover it,
    falling back to equal weight when no decomposition weights exist. The result
    is the LAST ``history_months`` calendar months, chronologically ordered, so it
    flows directly into the forecast fan as the actual-demand line.

    Args:
        series: The built input demand series for one market.
        weights: ``primitive_id -> weight`` from the decomposition.
        history_months: How many trailing months to retain.

    Returns:
        A chronologically-keyed ``{"YYYY-MM-01": value}`` history ({} if empty).
    """
    sums: dict[str, float] = {}
    wsums: dict[str, float] = {}
    for s in series:
        obs = s.observations
        if not obs:
            continue
        w = weights.get(s.primitive_id, 1.0)
        if w <= 0.0:
            w = 1.0
        for month, value in obs.items():
            sums[month] = sums.get(month, 0.0) + value * w
            wsums[month] = wsums.get(month, 0.0) + w

    aggregated = {
        month: sums[month] / wsums[month] for month in sums if wsums.get(month, 0.0) > 0
    }
    ordered = _sort_by_month(aggregated)
    if history_months > 0 and len(ordered) > history_months:
        tail = list(ordered.items())[-history_months:]
        ordered = dict(tail)
    return ordered


def _sort_by_month(series: dict[str, float]) -> dict[str, float]:
    """Return ``series`` re-keyed in chronological order (tolerating odd keys)."""

    def _key(item: tuple[str, float]) -> tuple[int, str]:
        try:
            parse_month_key(item[0])
            return (0, item[0])
        except ValueError:
            return (1, item[0])

    return dict(sorted(series.items(), key=_key))


def _merge_top_drivers(
    forecasts: list[Forecast],
    weights: dict[str, float],
) -> list[dict[str, Any]]:
    """Merge and rank driver attributions across a market's forecasts.

    Driver weights are accumulated per name (primitive-weighted) and sorted by
    descending merged weight; the top :data:`_TOP_DRIVERS_LIMIT` are returned.

    Args:
        forecasts: The forecasts for one market.
        weights: ``primitive_id -> weight`` from the decomposition.

    Returns:
        A list of ``{"name": str, "weight": float}`` dicts, longest first.
    """
    merged: dict[str, float] = {}
    for fc in forecasts:
        pw = weights.get(_primitive_id_of(fc), 1.0)
        if pw <= 0.0:
            pw = 1.0
        for driver in fc.drivers:
            name = _driver_name(driver)
            if not name:
                continue
            merged[name] = merged.get(name, 0.0) + abs(_driver_weight(driver)) * pw

    ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
    return [{"name": name, "weight": weight} for name, weight in ranked[:_TOP_DRIVERS_LIMIT]]


def _driver_name(driver: dict[str, Any]) -> str:
    """Best-effort driver display name from an adaptive driver dict."""
    for key in ("name", "driver_name", "dataset", "title", "id"):
        value = driver.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if value is not None and not isinstance(value, (dict, list)):
            return str(value)
    return ""


def _driver_weight(driver: dict[str, Any]) -> float:
    """Best-effort driver weight from an adaptive driver dict (0.0 if absent)."""
    for key in ("weight", "attribution", "score", "importance", "contribution"):
        value = driver.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


# --------------------------------------------------------------------------- #
# Markdown rendering                                                          #
# --------------------------------------------------------------------------- #


def render_markdown(report_json: dict[str, Any]) -> str:
    """Render the JSON report as readable GitHub-flavoured Markdown.

    The output leads with the idea (H1), a prominent v1 demand-only warning, a
    ranked table (market | verdict | composite | slope | uncertainty), then a
    per-market section with a trajectory summary, top drivers, rationale and any
    flags.

    Args:
        report_json: The dict produced by :func:`build_report_json`.

    Returns:
        A Markdown document string.
    """
    raw_text = report_json.get("raw_text") or "(idea)"
    idea_id = report_json.get("idea_id", "")
    generated_at = report_json.get("generated_at")
    limitation = report_json.get("limitation", LIMITATION_NOTE)
    markets: list[dict[str, Any]] = report_json.get("markets", [])

    lines: list[str] = []
    lines.append(f"# Demand Compass — {raw_text}")
    lines.append("")
    lines.append(f"> ⚠️ **{limitation}** — ranking is demand-only; supply is a")
    lines.append("> neutral placeholder, so verdicts reflect demand signal alone.")
    lines.append("")
    meta = f"**Idea ID:** `{idea_id}`"
    if generated_at:
        meta += f"  ·  **Generated:** {generated_at}"
    lines.append(meta)
    lines.append("")

    # --- Ranked table ---
    lines.append("## Ranked markets")
    lines.append("")
    if markets:
        lines.append("| Rank | Market | Verdict | Composite | Demand slope | Uncertainty |")
        lines.append("| ---: | :----- | :------ | --------: | -----------: | ----------: |")
        for rank, m in enumerate(markets, start=1):
            lines.append(
                f"| {rank} "
                f"| {_md_market_name(m)} "
                f"| {_verdict_badge(m.get('verdict', ''))} "
                f"| {_fmt(m.get('composite_score'))} "
                f"| {_fmt(m.get('demand_slope'))} "
                f"| {_fmt(m.get('uncertainty'))} |"
            )
    else:
        lines.append("_No markets ranked — see flags below._")
    lines.append("")

    # --- Per-market sections ---
    for m in markets:
        lines.extend(_render_market_section(m))

    # --- Dropped series ---
    dropped: list[dict[str, Any]] = report_json.get("dropped_series", [])
    if dropped:
        lines.append("## Dropped series")
        lines.append("")
        lines.append("| Primitive | Market | Points | Reason |")
        lines.append("| :-------- | :----- | -----: | :----- |")
        for d in dropped:
            lines.append(
                f"| {d.get('primitive_id', '')} "
                f"| {d.get('market', '')} "
                f"| {d.get('n_points', 0)} "
                f"| {d.get('reason', '')} |"
            )
        lines.append("")

    # --- Global flags ---
    flags: list[str] = report_json.get("flags", [])
    lines.append("## Run flags")
    lines.append("")
    if flags:
        for flag in flags:
            lines.append(f"- {flag}")
    else:
        lines.append("- _none_")
    lines.append("")

    return "\n".join(lines)


def _render_market_section(market: dict[str, Any]) -> list[str]:
    """Render one per-market Markdown section."""
    lines: list[str] = []
    name = _md_market_name(market)
    lines.append(f"## {name} — {_verdict_badge(market.get('verdict', ''))}")
    lines.append("")
    lines.append(f"_{market.get('rationale', '')}_")
    lines.append("")

    lines.append(
        "- **Composite:** "
        f"{_fmt(market.get('composite_score'))}  ·  "
        f"**Slope:** {_fmt(market.get('demand_slope'))}  ·  "
        f"**Convexity:** {_fmt(market.get('demand_convexity'))}"
    )
    lines.append(
        "- **Uncertainty (p90−p10 width):** "
        f"{_fmt(market.get('uncertainty'))}  ·  "
        f"**Driver robustness:** {_fmt(market.get('driver_robustness'))}  ·  "
        f"**Supply density:** {_fmt(market.get('supply_density'))} (v1 stub)"
    )
    lines.append("")

    lines.append(_trajectory_summary(market))
    lines.append("")

    drivers: list[dict[str, Any]] = market.get("top_drivers", [])
    lines.append("**Top drivers:**")
    if drivers:
        for d in drivers:
            lines.append(f"- {d.get('name', '?')} ({_fmt(d.get('weight'))})")
    else:
        lines.append("- _no driver attribution available_")
    lines.append("")

    flags: list[str] = market.get("flags", [])
    if flags:
        lines.append("**Flags:**")
        for flag in flags:
            lines.append(f"- {flag}")
        lines.append("")

    return lines


def _trajectory_summary(market: dict[str, Any]) -> str:
    """One-line p50 trajectory summary with the surrounding p10/p90 band."""
    p50: dict[str, float] = market.get("p50_trajectory", {})
    p10: dict[str, float] = market.get("p10_band", {})
    p90: dict[str, float] = market.get("p90_band", {})
    if not p50:
        return "**Trajectory:** _no p50 forecast available._"

    months = list(p50.keys())
    first_m, last_m = months[0], months[-1]
    first_v, last_v = p50[first_m], p50[last_m]

    band_parts: list[str] = []
    if last_m in p10:
        band_parts.append(f"p10 {_fmt(p10[last_m])}")
    if last_m in p90:
        band_parts.append(f"p90 {_fmt(p90[last_m])}")
    band = f" (band: {', '.join(band_parts)})" if band_parts else ""

    return (
        "**Trajectory (p50):** "
        f"{first_m} {_fmt(first_v)} → {last_m} {_fmt(last_v)}"
        f" over {len(months)} months{band}."
    )


# --------------------------------------------------------------------------- #
# Formatting helpers                                                          #
# --------------------------------------------------------------------------- #


def _verdict_badge(verdict: str) -> str:
    """Decorate a verdict string with an at-a-glance emoji badge."""
    badges = {"enter": "🟢 enter", "wait": "🟡 wait", "skip": "🔴 skip"}
    return badges.get(verdict, verdict or "—")


def _md_market_name(market: dict[str, Any]) -> str:
    """Human-readable market label with its ISO code in parentheses."""
    iso = market.get("market", "")
    label = market.get("label", iso)
    if label and label != iso:
        return f"{label} ({iso})"
    return str(iso)


def _fmt(value: Any) -> str:
    """Format a numeric value to 4 significant-ish places; ``n/a`` for None."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        f = float(value)
        if abs(f) < 1e-9:  # snap floating-point noise (e.g. -3.5e-18) to a clean zero
            return "0"
        return f"{f:.4g}"
    return str(value)
