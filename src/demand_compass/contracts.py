"""Core data contracts (SPEC §7) + the LangGraph state object (SPEC §5).

Every other module imports from here. These models are the frozen interface
the rest of the pipeline is built against, so keep them stable.
"""

from __future__ import annotations

import hashlib
import math
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------- #
# Month / date helpers (monthly series use first-of-month "YYYY-MM-01" keys)  #
# --------------------------------------------------------------------------- #

DATE_FMT = "%Y-%m-%d"


def parse_month_key(key: str) -> date:
    """Parse a "YYYY-MM-01" key, asserting it is aligned to the first of the month."""
    d = datetime.strptime(key, DATE_FMT).date()
    if d.day != 1:
        raise ValueError(f"month key {key!r} must be first-of-month (YYYY-MM-01)")
    return d


def month_key(d: date) -> str:
    """Canonical "YYYY-MM-01" string for a date (day is forced to 1)."""
    return date(d.year, d.month, 1).strftime(DATE_FMT)


def next_month(d: date) -> date:
    """First day of the month following ``d``."""
    year, month = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return date(year, month, 1)


def months_between(a: date, b: date) -> int:
    """Whole-month delta from ``a`` to ``b`` (negative if b precedes a)."""
    return (b.year - a.year) * 12 + (b.month - a.month)


def make_idea_id(raw_text: str) -> str:
    """Deterministic id for an idea so identical input reproduces the same id."""
    norm = " ".join(raw_text.lower().split())
    return "idea_" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Contracts                                                                   #
# --------------------------------------------------------------------------- #


class CategoryPrimitive(BaseModel):
    """One weighted facet an idea decomposes into (SPEC §7)."""

    id: str
    label: str
    weight: float = Field(ge=0.0, le=1.0)  # 0..1; weights across a decomposition sum to ~1
    seed_keywords: list[str] = Field(min_length=3, max_length=20)  # search terms -> demand pull
    # Domain / economic "driver-hint" terms that anchor Sybilion's driver search (e.g.
    # "mental health", "consumer health spending") — distinct from the literal search
    # terms in seed_keywords. Optional: empty falls back to label + seed_keywords.
    driver_keywords: list[str] = Field(default_factory=list, max_length=20)
    sybilion_driver_categories: list[int] = Field(min_length=1)  # macro families, Appendix B (1..48)

    @field_validator("seed_keywords")
    @classmethod
    def _clean_keywords(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for kw in v:
            k = kw.strip()
            if k and k.lower() not in seen:
                seen.add(k.lower())
                cleaned.append(k)
        if len(cleaned) < 3:
            raise ValueError("need >= 3 distinct non-empty seed_keywords")
        return cleaned[:20]

    @field_validator("driver_keywords")
    @classmethod
    def _clean_driver_keywords(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for kw in v:
            k = kw.strip()
            if k and k.lower() not in seen:
                seen.add(k.lower())
                cleaned.append(k)
        return cleaned[:20]

    @field_validator("sybilion_driver_categories")
    @classmethod
    def _check_driver_codes(cls, v: list[int]) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for code in v:
            if not (1 <= code <= 48):
                raise ValueError(f"driver category {code} out of Appendix B range 1..48")
            if code not in seen:
                seen.add(code)
                out.append(code)
        return out


class IdeaDecomposition(BaseModel):
    """The output of the decompose stage (SPEC §7/§8.1)."""

    idea_id: str
    raw_text: str
    primitives: list[CategoryPrimitive] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def _normalize_weights(self) -> IdeaDecomposition:
        total = sum(p.weight for p in self.primitives)
        if total <= 0:
            raise ValueError("primitive weights sum to 0; cannot normalize")
        if abs(total - 1.0) > 1e-9:
            for p in self.primitives:
                p.weight = p.weight / total
        return self


class Market(BaseModel):
    """A candidate market (SPEC §7). Region code is Sybilion ISO numeric (Appendix A)."""

    iso_alpha2: str
    sybilion_region_code: int
    label: str


class DemandSeries(BaseModel):
    """A gapless monthly demand series for one (primitive x market) (SPEC §7/§8.3)."""

    primitive_id: str
    market_iso: str
    freq: Literal["monthly"] = "monthly"
    observations: dict[str, float]  # "YYYY-MM-01" -> value; gapless, chronological, >= 60 keys
    source_blend: dict[str, float] = Field(default_factory=lambda: {"google_trends": 1.0})

    @field_validator("observations")
    @classmethod
    def _validate_observations(cls, v: dict[str, float]) -> dict[str, float]:
        if len(v) < 60:
            raise ValueError(f"need >= 60 monthly points, got {len(v)}")
        items = sorted((parse_month_key(k), float(val)) for k, val in v.items())
        for d, val in items:
            if not math.isfinite(val):
                raise ValueError(f"non-finite observation at {month_key(d)}")
        for prev, cur in zip(items, items[1:], strict=False):
            if cur[0] == prev[0]:
                raise ValueError(f"duplicate month {month_key(cur[0])}")
            if next_month(prev[0]) != cur[0]:
                raise ValueError(f"gap between {month_key(prev[0])} and {month_key(cur[0])}")
        return {month_key(d): val for d, val in items}


class Forecast(BaseModel):
    """Parsed Sybilion forecast.json for one series (SPEC §7/§8.4).

    NOTE: forecast.json's internal schema is undocumented in the OpenAPI spec; the
    forecast node parses it adaptively into this shape. ``point`` and ``quantiles``
    are date->value maps; ``quantiles`` keys are "p10"/"p50"/"p90".
    """

    series_ref: str
    soft_horizon: int = 6
    point: dict[str, float]
    quantiles: dict[str, dict[str, float]]
    drivers: list[dict[str, Any]] = Field(default_factory=list)
    job_id: str


class MarketScore(BaseModel):
    """Asymmetry score for one market (SPEC §7/§8.6)."""

    idea_id: str
    market_iso: str
    demand_slope: float  # slope of p50 over horizon
    demand_convexity: float  # second difference of p50
    uncertainty: float  # normalized (p90-p10) width
    driver_robustness: float  # inverse concentration of attribution
    supply_density: float | None = None  # v2 (neutral constant in v1)
    composite_score: float


class Ranking(BaseModel):
    """Final ranked output for one idea (SPEC §7)."""

    idea_id: str
    ranked: list[MarketScore]
    generated_at: datetime


# --------------------------------------------------------------------------- #
# LangGraph state (SPEC §5: one typed object threaded through every node)      #
# --------------------------------------------------------------------------- #


class DroppedSeries(BaseModel):
    """Record of a (primitive x market) series dropped before forecasting."""

    primitive_id: str
    market_iso: str
    reason: str
    n_points: int = 0


class CompassState(BaseModel):
    """Typed state threaded through the LangGraph pipeline.

    Each node returns a partial dict of updates; LangGraph merges them into this
    model. Fields default to empty so partial runs (and tests) stay valid.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    idea_id: str = ""
    raw_text: str = ""
    decomposition: IdeaDecomposition | None = None
    markets: list[Market] = Field(default_factory=list)
    series: list[DemandSeries] = Field(default_factory=list)
    dropped_series: list[DroppedSeries] = Field(default_factory=list)
    supply: dict[str, float] = Field(default_factory=dict)
    forecasts: list[Forecast] = Field(default_factory=list)
    ranking: Ranking | None = None
    report_json: dict[str, Any] | None = None
    report_md: str | None = None
    flags: list[str] = Field(default_factory=list)
