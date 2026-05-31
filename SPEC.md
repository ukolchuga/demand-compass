# SPEC — Demand Compass

> Working name. An agent harness that takes a free-text app idea and returns a ranked list of markets to enter, by forecasting the demand waves the idea would ride (Sybilion) against how saturated each market's supply already is.

**Status:** no open decisions. Everything needed to start building is locked below.

---

## 1. Purpose (one line)

Idea in → ranked markets out, each with a forecast demand trajectory, uncertainty band, the macro drivers behind it, and a saturation read — so you build for where demand is heading and supply is still thin.

## 2. What this does and does NOT do

**Does:** market *selection* and *timing*. "Your idea decomposes into these category waves; here is each wave's 6-month forecast and uncertainty in each candidate market, the drivers pushing it, and how crowded that market is — so enter here, wait there, skip that."

**Does not:** predict a specific app's downloads or revenue, grade execution, or forecast sub-monthly. Sybilion extrapolates an existing monthly series with history; it cannot score a product that doesn't exist yet. We forecast the *category demand wave*, not the idea's success. Treat the demand signal as **relative momentum**, not absolute volume.

**Two distinct "category" concepts — never conflate:**
- **App-demand primitive** — what you forecast (e.g. "AI journaling", "wellness", "dev tools"). Sourced from Google Trends. Defines the input series.
- **Sybilion driver category** — one of 48 macro families (Health, Services, Income & consumption, Financial Data, …) passed in `filters.categories` to bias which external datasets Sybilion uses to *explain* the forecast. Does NOT identify your series. See Appendix B.

## 3. Goals / non-goals

Goals: a reproducible pipeline; honest uncertainty (bands surfaced, never hidden); cold-start handling for novel ideas via decomposition into established primitives; bounded cost (each Sybilion job pre-charges 1000 credits — validate before spending).

Non-goals: a UI (v1 is CLI + JSON/Markdown report), real-time updates, absolute market sizing, anything sub-monthly.

## 4. Decisions (locked)

1. **Stack.** Python 3.12, `uv` for deps, LangGraph for orchestration, Pydantic v2 for contracts, `httpx` for HTTP. Decompose LLM via the Anthropic API (default model `claude-sonnet`, configurable).
2. **Trends access.** Apify Google Trends actor, pulling **full history** (timeframe `2004-present`) so every series clears the ≥60-point floor with margin. `pytrends` is a documented fallback only, not a code path in v1.
3. **v1 scope.** Demand axis only — supply stubbed to a neutral constant. Single source (Trends). Single idea end-to-end. Supply axis, multi-source blend, and trust ledger are v2.
4. **Forecast parameters (locked constants).** `pipeline_version="v1"`, `frequency="monthly"`, `soft_horizon=6`, `hard_horizon` omitted, `backtest=false` (v1), `recency_factor=0.5`, `filters.limit=1000`. Minimum series length therefore **≥60 monthly points**; series shorter than 60 are dropped and flagged.
5. **Candidate markets (locked v1 set).** Germany, Austria, Switzerland, United Kingdom, United States, Netherlands. Region codes in Appendix A.

## 5. Architecture

LangGraph state graph; one typed state object threaded through nodes:

```
idea → decompose → resolve → series-build → forecast (Sybilion)
                                          ↘ supply-estimate (v2, stubbed in v1)
                                 → asymmetry-score → report
```

`decompose` is the only stage with real judgment; everything downstream is deterministic plumbing.

## 6. Data sources

| Signal | Source | Shape | Notes |
|---|---|---|---|
| Demand (search momentum) | Google Trends via Apify | monthly, by ISO country, full history | relative 0–100, sampled; cache raw pulls |
| Forecast + drivers + bands | Sybilion API | async monthly | the engine; see §9 |
| Demand (topic attention) | Wikipedia Pageviews API | monthly per article, by language project | v2 blend |
| Demand (dev tooling) | npm / PyPI download APIs | monthly, absolute | v2 blend, dev-adjacent primitives only |
| Supply / saturation | app-store counts, GitHub repos, funding | per region | v2; the axis Sybilion can't give |

## 7. Core data contracts (Pydantic)

```python
class CategoryPrimitive(BaseModel):
    id: str
    label: str
    weight: float                          # 0..1; weights across a decomposition sum to ~1
    seed_keywords: list[str]               # 3..20; feeds Trends pull + Sybilion metadata.keywords
    sybilion_driver_categories: list[int]  # macro driver families, codes from Appendix B (NOT app category)

class IdeaDecomposition(BaseModel):
    idea_id: str
    raw_text: str
    primitives: list[CategoryPrimitive]    # 2–4; bounds forecast credit cost

class Market(BaseModel):
    iso_alpha2: str                        # "DE"
    sybilion_region_code: int              # ISO numeric, Appendix A (276 for DE)
    label: str

class DemandSeries(BaseModel):
    primitive_id: str
    market_iso: str
    freq: Literal["monthly"] = "monthly"
    observations: dict[str, float]         # "YYYY-MM-01" -> value; gapless, chronological, >= 60 keys
    source_blend: dict[str, float]

class Forecast(BaseModel):
    series_ref: str
    soft_horizon: int = 6
    point: dict[str, float]                # from forecast.json
    quantiles: dict[str, dict[str, float]] # p10/p50/p90 -> {date: value}
    drivers: list[dict]                    # ranked attribution from forecast.json
    job_id: str

class MarketScore(BaseModel):
    idea_id: str
    market_iso: str
    demand_slope: float                    # slope of p50 over horizon
    demand_convexity: float                # second difference of p50
    uncertainty: float                     # normalized (p90-p10) width
    driver_robustness: float               # inverse concentration of attribution
    supply_density: float | None = None    # v2 (neutral constant in v1)
    composite_score: float

class Ranking(BaseModel):
    idea_id: str
    ranked: list[MarketScore]
    generated_at: datetime
```

## 8. Stage specs

### 8.1 decompose  (LLM — the load-bearing stage)
- Input: `raw_text`.
- Prompt the LLM to return 2–4 weighted `CategoryPrimitive`s, each with a 3–20 keyword basket. Soft membership, not hard assignment — the best ideas sit *between* categories, and a novel category with no history is reconstructed from its established primitives.
- The same call (or a second one) assigns each primitive its `sybilion_driver_categories` by picking the relevant codes from Appendix B.
- Output: `IdeaDecomposition`, weights normalized to sum 1.
- Acceptance: valid JSON to contract; weights sum 1±0.01; ≥3 keywords and ≥1 driver category per primitive.

### 8.2 resolve
- Markets: fixed v1 set (§4.5) → `Market` objects with region codes from Appendix A. (Catalog is fetched live at M0 and cached, but v1 markets are pinned.)
- Driver categories already assigned in decompose; this stage just validates codes are in Appendix B range (1–48) and dedups.

### 8.3 series-build
- For each (primitive × market): pull the keyword basket from Trends (Apify) for that ISO country, full history, monthly. Average/normalize the basket into one 0–1 monthly series.
- End the series at the **last complete calendar month** (avoid partial current-month Trends noise). This satisfies the API recency rule (latest point within the trailing 12 months).
- Enforce **≥60 gapless monthly points** (soft_horizon=6 floor). Series below 60 are dropped and flagged.
- Cache all raw Trends pulls keyed by (keyword, country, window) — Apify is metered and rate-limited.
- Output: `list[DemandSeries]` with `observations` as a `"YYYY-MM-01" -> float` dict.

### 8.4 forecast  (Sybilion — see §9)
- For each series: build the payload, `validate_forecast_data` (free, local) first, then `submit_forecast`.
- Poll until complete with backoff (~30s → 45s → 1m → 2m), then fetch `forecast.json` via `get_forecast_artifact`.
- Concurrency: cap in-flight jobs at the account tier limit (3 / 5 / 10). Submit up to the cap, poll, refill — never serialize submit→wait→submit.
- Budget guard: 1000 credits pre-charged per job. Compute `n_primitives × n_markets × 1000` up front; abort with a clear message if it exceeds the configured ceiling. Handle HTTP 402 (insufficient credits) by surfacing the returned Stripe link, not retrying.
- Output: `list[Forecast]`.

### 8.5 supply-estimate  (v2 — stubbed in v1)
- v1: return a neutral constant `supply_density = 0.5` for every market so the scorer runs unchanged.
- v2: competitor counts from app-store category listings, GitHub repo counts, funding density per region → normalized 0–1.

### 8.6 asymmetry-score
- Per market from `forecast.json`: `demand_slope` (slope of p50), `demand_convexity` (2nd difference), `uncertainty` (normalized p90−p10 width), `driver_robustness` (inverse concentration of attribution — diffuse = robust, single-driver = fragile).
- Composite (weights in config): reward slope × convexity × driver_robustness; multiply by `1/supply_density` (neutral in v1). Surface uncertainty beside the score, don't bury it.
- Target cell: **rising demand × thin supply**. v1 ranks demand-only and must label that limitation in output.
- Output: `Ranking`.

### 8.7 report
- Per idea: ranked markets, each with verdict (enter / wait / skip), p50 trajectory + p10/p90 band, top drivers, one-line rationale, flags (short series dropped, single-driver fragility, demand-only v1). Emit JSON + Markdown.

## 9. Sybilion integration (exact)

- Base URL `https://api.sybilion.dev`; API key in `SYBILION_API_KEY`. Canonical schema: `https://sybilion.dev/openapi.yaml` — generate/validate models against it; do not hand-transcribe field types.
- **Forecast is async:** `POST /api/v1/forecasts` → 202 + job UUID → poll `GET /api/v1/forecasts/:id` until `completed` → `GET /api/v1/forecasts/:id/artifacts/forecast.json`.
- **submit payload (locked fields):**
  ```json
  {
    "pipeline_version": "v1",
    "frequency": "monthly",
    "soft_horizon": 6,
    "backtest": false,
    "recency_factor": 0.5,
    "timeseries": { "2015-01-01": 0.42, "...": "...", "2025-04-01": 0.71 },
    "timeseries_metadata": {
      "title": "<>=20 chars, e.g. 'AI journaling search demand in Germany'",
      "description": "<=2048 chars; normalized Google Trends interest for the keyword basket in this country",
      "keywords": ["<= 20 items, the primitive seed keywords"]
    },
    "filters": { "regions": [276], "categories": [9, 10], "limit": 1000 }
  }
  ```
- **Constraints honored in validation:** monthly only; month-aligned `YYYY-MM-01` keys; chronological; no gaps/dupes; finite values; **≥60 points** (soft_horizon=6); latest point within trailing 12 months, not future.
- **filters semantics:** `regions` and `categories` are integer codes that *bias driver-dataset selection* (discovery-only, not cross-checked). `regions` = ISO numeric (Appendix A); `categories` = macro families 1–48 (Appendix B).
- **Limits / cost:** 1000 credits pre-charged per job; concurrent-job cap 3/5/10 by tier; 30 submissions/min. Use REST/SDK for the pipeline (the MCP server is for interactive exploration, not the batch loop).

## 10. Project layout

```
demand-compass/
  pyproject.toml          # uv-managed
  .env.example            # ANTHROPIC_API_KEY, SYBILION_API_KEY, APIFY_TOKEN
  src/demand_compass/
    contracts.py          # §7 models
    graph.py              # LangGraph wiring §5
    catalog.py            # Appendix A/B constants + live fetch/cache
    nodes/
      decompose.py
      resolve.py
      series.py
      forecast.py
      supply.py           # v2 (v1 returns 0.5)
      score.py
      report.py
    clients/{sybilion.py, trends.py}
    cache.py
  tests/
  cli.py                  # `compass run "an AI dream journal app"`
```

## 11. Build order (vertical slice first)

- **M0** Skeleton, config, Sybilion auth check, live catalog fetch + cache (sanity-check against Appendix A/B).
- **M1** `decompose` → validated `IdeaDecomposition` incl. driver categories.
- **M2** `resolve` (pin markets, validate driver codes).
- **M3** `series-build` via Apify Trends, ≥60-point floor enforced, last-complete-month end.
- **M4** `forecast`: validate → submit → poll → `forecast.json`, concurrency-capped + budget-guarded.
- **M5** `score` (demand-only, supply=0.5) + `report` → end-to-end v1 ranking for one idea.
- **M6 (v2)** Wikipedia + registry blend; real `supply-estimate`; `backtest=true` + trust ledger.

## 12. Acceptance criteria (v1)

- Given a free-text idea, output ≥3 ranked markets, each with p50 trajectory, p10/p90 band, ≥1 driver, and a verdict — fully end-to-end.
- Every Sybilion call is `validate`d before submission; the run stays within the configured credit ceiling or aborts cleanly.
- Reproducible: same idea + same data window → same ranking (raw Trends pulls cached).
- Output explicitly labels the v1 demand-only limitation.

## 13. Risks & mitigations

- **Trends is relative + noisy** → cache pulls; treat as momentum not magnitude; blend sources in v2.
- **≥60-point floor** → pull full history via Apify; drop/flag short series; decomposition rescues novel categories.
- **Credit burn** → validate before submit; cap concurrency; hard budget ceiling; surface 402 Stripe link instead of retrying.
- **Category confusion** → contracts and Appendix B keep app primitives and Sybilion driver categories strictly separate.
- **Overclaiming** → report always frames output as market timing/selection, never product-success.

---

## Appendix A — Market region codes (Sybilion ISO numeric)

| Market | ISO α2 | Region code |
|---|---|---|
| Germany | DE | 276 |
| Austria | AT | 40 |
| Switzerland | CH | 756 |
| Netherlands | NL | 528 |
| United Kingdom | GB | 826 |
| United States | US | 840 |
| France | FR | 250 |
| Europe (aggregate) | — | 1003 |
| World (aggregate) | — | 1001 |

## Appendix B — Sybilion driver categories (codes 1–48)

Top level: 1 Society & environment · 2 Economy · 3 Economic sectors & enterprises · 4 Labour · 5 Government · 6 Financial Data.

Most relevant for consumer/app demand attribution:
7 Population · 8 Education, research & culture · 9 Income, consumption & living conditions · 10 Health · 14 Housing · 18 Wholesale & retail trade · 20 Processed food & consumables · 24 Services · 26 Accommodation, food service & tourism · 31 Enterprises · 32 Labour market · 34 Earnings · 40 Equities · 42 Market Indices · 45 Interest Rates · 47 Exchange Rates.

Starter primitive → driver-category heuristic (the decompose LLM generalizes from this):

| App primitive type | Driver categories |
|---|---|
| Consumer wellness / health | 9, 10 |
| Fintech / payments | 9, 40, 42, 45 |
| B2B SaaS / productivity | 24, 31, 32 |
| E-commerce / retail | 18, 9, 20 |
| Education / edtech | 8, 9 |
| Travel / hospitality | 26, 9, 47 |
| Dev tools | 24, 31 |
