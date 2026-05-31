# INTERFACES — Demand Compass v1 (authoritative)

This file is the **frozen public contract** every module is built against. Implement each
module's public API *exactly* as written here so independently-written modules compose.
`contracts.py`, `config.py`, `exceptions.py` are already implemented — read them; do not change them.

**Ground rules for every implementation file**
- Python 3.12, full type hints, `from __future__ import annotations` at top.
- Match the surrounding style of `contracts.py`/`config.py` (docstrings, naming).
- Network I/O uses `httpx.AsyncClient`. Nodes and clients are **async**.
- Import shared models from `demand_compass.contracts`, settings from `demand_compass.config`,
  errors from `demand_compass.exceptions`.
- After writing your file, self-check with: `.venv/bin/ruff check <file>` and
  `.venv/bin/python -m py_compile <file>`. Do **not** run the full test suite or import sibling
  modules that may not exist yet. Do **not** edit `pyproject.toml`, other source files, or run `uv`.
- No secrets in code. Never actually call a paid endpoint at import time.

---

## Node dependency-injection pattern (IMPORTANT)

Every node is an `async` function taking `state` plus keyword-only injected deps:

```python
async def NODE(state: CompassState, *, settings: Settings, <deps...>) -> dict[str, Any]: ...
```

It returns a **partial update dict** (the keys of `CompassState` it sets). `graph.py` wires nodes
with `functools.partial(NODE, settings=settings, <deps>)` so LangGraph calls them with just `state`.
Tests call nodes directly with fakes. Network nodes accept an optional client; **if injected, use it
directly (do not close it); if `None`, construct one from `settings` inside `async with`.**

`flags` updates are **appended**: return `{"flags": state.flags + [..]}` (never drop existing flags).

---

## cache.py

```python
class DiskCache:
    def __init__(self, cache_dir: Path) -> None
    def get_json(self, namespace: str, key: str) -> Any | None      # None if missing/unreadable
    def set_json(self, namespace: str, key: str, value: Any) -> None # writes cache_dir/namespace/<key>.json
    @staticmethod
    def make_key(*parts: object) -> str                              # sha256 hex of "|".join(map(str,parts))

def trends_cache_key(keyword: str, geo: str, timeframe: str) -> str  # DiskCache.make_key("trends", keyword.lower(), geo, timeframe)
def decompose_cache_key(raw_text: str, model: str) -> str
```
Namespaces used elsewhere: `"trends"`, `"catalog"`, `"decompose"`, `"forecast_artifact"`.
JSON dump with `ensure_ascii=False, indent=2`. Create dirs lazily. Reads tolerate missing files.

---

## catalog.py  (SPEC §8.2, Appendix A/B)

```python
MARKET_REGION_CODES: dict[str, int]   # ISO α2 -> Sybilion region code, Appendix A:
#   DE 276, AT 40, CH 756, NL 528, GB 826, US 840, FR 250  (aggregates: Europe 1003, World 1001 — separate consts)
EUROPE_REGION_CODE = 1003
WORLD_REGION_CODE = 1001
TRENDS_GEO: dict[str, str]            # ISO α2 -> Google Trends geo (identity for these: "DE"->"DE", "GB"->"GB", "US"->"US", ...)
V1_MARKETS: list[Market]             # pinned v1 set in this order: DE, AT, CH, GB, US, NL (labels: Germany, Austria, Switzerland, United Kingdom, United States, Netherlands)
DRIVER_CATEGORIES: dict[int, str]    # 1..48 -> name, Appendix B (use the live names; see docs/sybilion-openapi list_categories output / SPEC App. B)
PRIMITIVE_DRIVER_HEURISTIC: dict[str, list[int]]   # SPEC App. B starter table, keys lowercased:
#   "consumer wellness / health":[9,10], "fintech / payments":[9,40,42,45], "b2b saas / productivity":[24,31,32],
#   "e-commerce / retail":[18,9,20], "education / edtech":[8,9], "travel / hospitality":[26,9,47], "dev tools":[24,31]

class Catalog(BaseModel):
    regions: dict[int, str]
    categories: dict[int, str]

async def fetch_catalog(client, cache: DiskCache | None = None) -> Catalog
    # client is any object with async list_regions()/list_categories() returning list[dict] with "id"/"code"/"name".
    # regions keyed by "code" (ISO numeric) when present else "id"; categories keyed by "id". Cache under "catalog".
    # On any exception, fall back to the built-in constants and DRIVER_CATEGORIES. Use TYPE_CHECKING for the client type.

def validate_driver_categories(codes: Iterable[int]) -> list[int]
    # keep ints in 1..48, dedupe preserving order, sort ascending. Raise exceptions.DecomposeError if none remain.

def region_code_for(iso2: str) -> int           # MARKET_REGION_CODES[iso2.upper()]
def check_catalog_against_appendix(catalog: Catalog) -> list[str]   # human-readable mismatch warnings ([] if all good)
```

---

## clients/sybilion.py  (SPEC §9; contract in docs/sybilion-openapi.yaml)

Base `{base_url}/api/v1/...`. Auth header `Authorization: Bearer <api_key>`.

```python
class SubmitResult(BaseModel):
    job_id: str
    poll_url: str | None = None
    run_id: str | None = None
    raw: dict[str, Any] = {}

class JobStatus(BaseModel):
    job_id: str
    status: str                       # queued|running|completed|failed|canceled
    artifacts: list[dict[str, Any]] = []
    pipeline_error: dict[str, Any] | None = None
    settled: bool = False
    raw: dict[str, Any] = {}
    @property
    def is_terminal(self) -> bool     # status in {completed, failed, canceled}
    @property
    def artifact_names(self) -> list[str]

def build_forecast_payload(series: DemandSeries, *, title: str, description: str,
    keywords: list[str], regions: list[int], categories: list[int], settings: Settings) -> dict
    # Assembles the locked submit body (SPEC §9): pipeline_version, frequency, soft_horizon, backtest,
    # recency_factor, timeseries(=series.observations), timeseries_metadata{title,description,keywords[:20]},
    # filters{regions, categories, limit=settings.filters_limit}. Do NOT include hard_horizon or strictly_positive.

def validate_forecast_data(payload: dict, *, min_points: int = 60, now: date | None = None) -> list[dict[str, str]]
    # LOCAL validator (no network). Returns list of {"field","message"} problems; [] means valid. Checks:
    #   pipeline_version == "v1"; frequency == "monthly"; recency_factor in [0,1];
    #   at least one of soft_horizon/hard_horizon present, each int 1..12; if both, hard < soft;
    #   timeseries: >= min_points entries; every key parses as YYYY-MM-01 (first-of-month); strictly chronological,
    #     gapless (consecutive months), unique; all values finite; latest key not in the future and within the
    #     trailing 12 months of `now` (default: today); if strictly_positive truthy, all values >= 0;
    #   timeseries_metadata.title length 20..511; description length <= 2048; keywords <= 20 items each len 1..255.
    # Reuse contracts.parse_month_key / next_month for month logic.

class SybilionClient:
    def __init__(self, *, api_key: str | None, base_url: str,
                 client: httpx.AsyncClient | None = None, timeout: float = 30.0) -> None
    async def __aenter__(self) -> "SybilionClient"
    async def __aexit__(self, *exc) -> None      # closes only an internally-created client
    async def whoami(self) -> dict[str, Any]                          # GET /me
    async def list_regions(self) -> list[dict[str, Any]]              # GET /regions -> body["items"]
    async def list_categories(self) -> list[dict[str, Any]]          # GET /categories -> body["items"]
    async def submit_forecast(self, payload: dict[str, Any]) -> SubmitResult   # POST /forecasts (expects 202)
    async def get_forecast(self, job_id: str) -> JobStatus                     # GET /forecasts/{id}
    async def get_forecast_artifact(self, job_id: str, name: str = "forecast.json") -> dict[str, Any]  # GET artifact, json-decoded
    async def poll_until_complete(self, job_id: str, *, backoff: Sequence[float],
                                  timeout: float) -> JobStatus
        # poll get_forecast sleeping through `backoff` (last value repeats) until is_terminal or `timeout` elapsed.
        # raise exceptions.ForecastJobError on failed/canceled (include pipeline_error) or on timeout.

# Error mapping inside requests:
#   402 -> raise exceptions.InsufficientCreditsError(message, top_up_url=<from body/headers>) — NEVER retry.
#   422 -> raise exceptions.ForecastValidationError(details=body["details"]).
#   4xx/5xx otherwise -> raise exceptions.CompassError with status + body snippet.
def top_up_url_from_402(response: httpx.Response) -> str | None   # look for stripe/checkout url in JSON body or Location header
```
Use `asyncio.sleep` for backoff. Tests mock with `respx`.

---

## clients/trends.py  (SPEC §6/§8.3) — Google Trends via Apify

Apify run endpoint: `POST {apify_base_url}/v2/acts/{actor_path}/run-sync-get-dataset-items?token=<token>`
where `actor_path` = actor id with `/` replaced by `~` (e.g. `apify/google-trends-scraper` -> `apify~google-trends-scraper`).
Body = the actor input JSON. Response = JSON array of dataset items.

```python
class TrendsClient:
    def __init__(self, *, token: str | None, actor: str, base_url: str,
                 cache: DiskCache | None = None, timeframe: str = "2004-present",
                 client: httpx.AsyncClient | None = None, timeout: float = 120.0) -> None
    async def __aenter__/__aexit__
    async def fetch_keyword(self, keyword: str, geo: str) -> dict[str, float]
        # monthly "YYYY-MM-01" -> value (Google Trends 0..100 interest). Cache by trends_cache_key; return cached if present.
    async def fetch_basket(self, keywords: list[str], geo: str) -> dict[str, dict[str, float]]
        # keyword -> monthly series; gather concurrently (dedupe keywords). Skip keywords that error (log/flag upstream).

def build_actor_input(keyword: str, geo: str, timeframe: str) -> dict
    # Apify google-trends-scraper input. Reasonable shape (DOCUMENT as assumption — actor I/O unverified):
    # {"searchTerms":[keyword], "geo":geo, "timeRange":timeframe, "isMultiple":False,
    #  "isPublic":False, "outputMode":"interestOverTime", "maxItems":0}
def parse_actor_items(items: list[dict], keyword: str) -> dict[str, float]
    # DEFENSIVE. Items may be: per-date rows {"date"/"time"/"formattedTime": ..., keyword|"value"|"interest": num},
    # or a nested {"interestOverTime":{"timelineData":[{"time"|"formattedAxisTime": ..., "value":[v]}]}}.
    # Extract (date, value) pairs, parse dates loosely (epoch seconds, "YYYY-MM-DD", "Mon YYYY", etc.),
    # bucket to first-of-month; if multiple values per month, average; return {"YYYY-MM-01": float}.
    # Return {} if nothing parseable.
```
`TrendsError` on HTTP failure. Raw pulls are cached as the per-keyword monthly dict.

---

## nodes/decompose.py  (SPEC §8.1) — the load-bearing LLM stage

**Provider switch (`settings.decompose_provider`):** default `openai_oauth` calls OpenAI through the
Codex CLI's ChatGPT OAuth session (`clients/codex.py::CodexClient.complete_structured`, which runs
`codex exec` with `--output-schema` = `decomposition_json_schema()` and the prompt from
`build_decompose_prompt`); `anthropic` forces the Anthropic Messages API through the
`emit_decomposition` tool. Both return the same `{"primitives": [...]}` payload, parsed by
`parse_decomposition`. The injected `client` is provider-appropriate (a `CodexClient` or
`AsyncAnthropic`); graph.py binds it based on the provider. Cache key is `(raw_text, "<provider>:<model>")`.

```python
async def decompose(state: CompassState, *, settings: Settings,
                    client: Any | None = None, cache: DiskCache | None = None) -> dict[str, Any]
    # idea_id = state.idea_id or contracts.make_idea_id(state.raw_text).
    # If cache hit on decompose_cache_key(raw_text, model): reuse it. Else call Anthropic Messages API
    #   (anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)) with temperature=settings.decompose_temperature,
    #   model=settings.decompose_model, max_tokens=settings.decompose_max_tokens, forcing JSON via a tool /
    #   response prefix. Parse -> IdeaDecomposition (validators enforce 2..4 primitives, >=3 keywords,
    #   >=1 driver cat per primitive, weights normalized). Validate driver codes via catalog.validate_driver_categories.
    #   Cache the decomposition dict. On parse/contract failure raise exceptions.DecomposeError.
    # returns {"idea_id": idea_id, "decomposition": decomposition}

def build_decompose_messages(raw_text: str) -> tuple[str, list[dict]]   # (system_prompt, messages)
def decomposition_tool_schema() -> dict                                  # Anthropic tool input_schema for IdeaDecomposition
def parse_decomposition(raw_text: str, idea_id: str, payload: dict) -> IdeaDecomposition
```
The prompt MUST: explain app-demand primitives vs Sybilion driver categories (never conflate); ask for 2–4
weighted primitives (weights ~sum 1), each with 3–20 Google-Trends-friendly seed keywords and 1+ driver
category codes chosen from Appendix B (embed the 48 names + the starter heuristic table from `catalog.PRIMITIVE_DRIVER_HEURISTIC`/SPEC App. B). Emphasize soft membership; novel ideas reconstructed from established primitives.

---

## nodes/resolve.py  (SPEC §8.2)

```python
async def resolve(state: CompassState, *, settings: Settings,
                  sybilion: Any | None = None, cache: DiskCache | None = None) -> dict[str, Any]
    # markets = list(catalog.V1_MARKETS). Re-validate each primitive's sybilion_driver_categories with
    # catalog.validate_driver_categories (dedupe/range). Optionally fetch live catalog (catalog.fetch_catalog)
    # for an M0 sanity check; append any check_catalog_against_appendix warnings to flags (never fail on mismatch).
    # returns {"markets": markets, "decomposition": <decomposition with validated codes>, "flags": state.flags + warnings}
```

## nodes/supply.py  (SPEC §8.5 — v1 stub)

```python
async def supply_estimate(state: CompassState, *, settings: Settings) -> dict[str, Any]
    # supply = {m.iso_alpha2: settings.neutral_supply_density for m in state.markets}
    # returns {"supply": supply, "flags": state.flags + ["supply: v1 neutral stub (0.5) — ranking is demand-only"]}
```

---

## nodes/series.py  (SPEC §8.3)

```python
async def series_build(state: CompassState, *, settings: Settings,
                       trends: Any | None = None, cache: DiskCache | None = None,
                       today: date | None = None) -> dict[str, Any]
    # For each primitive × market: geo = catalog.TRENDS_GEO[market.iso_alpha2]; basket = trends.fetch_basket(primitive.seed_keywords, geo);
    #   monthly = normalize_basket(basket); monthly = end_at_last_complete_month(monthly, today or date.today());
    #   if len(monthly) >= settings.min_series_points: build DemandSeries(primitive_id, market.iso_alpha2, observations=monthly,
    #     source_blend={"google_trends":1.0}); else record DroppedSeries(reason="series too short", n_points=len).
    #   On TrendsError or empty basket -> DroppedSeries(reason=...). Gather across the grid with bounded concurrency.
    # returns {"series": [...], "dropped_series": [...], "flags": state.flags + [<one flag per dropped series>]}

def normalize_basket(basket: dict[str, dict[str, float]]) -> dict[str, float]
    # Align keyword series by month (union of months). Per month, value = mean over keywords that have that month
    # of (raw/100.0) clamped to [0,1]. Drop leading/trailing months not covered by >=1 keyword. Result is 0..1.
def last_complete_month(today: date) -> date          # first day of the month BEFORE today's month
def end_at_last_complete_month(series: dict[str, float], today: date) -> dict[str, float]
    # keep only keys <= last_complete_month(today); return chronologically-keyed dict.
```
The DemandSeries validator enforces gapless/≥60 — if normalize produces internal gaps, drop+flag that series.

---

## nodes/forecast.py  (SPEC §8.4/§9)

```python
async def forecast(state: CompassState, *, settings: Settings,
                   sybilion: Any | None = None, cache: DiskCache | None = None,
                   now: date | None = None) -> dict[str, Any]
    # 1) Budget guard FIRST: n_jobs = len(state.series); est = estimate_credits(n_jobs, settings.credits_per_job);
    #    if est > settings.credit_ceiling -> raise exceptions.BudgetExceededError(est, ceiling, n_jobs). (no spend)
    # 2) For each series: title,desc,kw = metadata_for_series(...); cats = driver_categories_for_series(decomp, primitive_id);
    #    regions = [region_code_for(series.market_iso)]; payload = build_forecast_payload(...).
    #    problems = validate_forecast_data(payload, min_points=settings.min_series_points, now=now);
    #    if problems: skip submit, add a flag (do NOT spend), continue.
    # 3) Submit+poll+fetch under asyncio.Semaphore(settings.max_concurrent_forecast_jobs) — submit up to cap, refill
    #    as jobs finish (one coroutine per series doing submit->poll_until_complete->get_forecast_artifact). Gather.
    # 4) Parse each forecast.json via parse_forecast_artifact -> Forecast(series_ref=f"{primitive_id}::{market_iso}", job_id=...).
    # InsufficientCreditsError propagates (surfaces top-up link, no retry). ForecastJobError for a single series -> flag+skip that series.
    # returns {"forecasts": [...], "flags": state.flags + [...]}

def estimate_credits(n_series: int, credits_per_job: int) -> int
def metadata_for_series(series: DemandSeries, decomposition: IdeaDecomposition, market: Market) -> tuple[str, str, list[str]]
    # title (>=20 chars): f"{primitive.label} search demand in {market.label}"; pad/extend if <20.
    # description (<=2048): explains normalized Google Trends interest for the keyword basket in this country.
    # keywords: primitive.seed_keywords[:20].
def driver_categories_for_series(decomposition: IdeaDecomposition, primitive_id: str) -> list[int]
def parse_forecast_artifact(artifact: dict, *, series_ref: str, job_id: str, soft_horizon: int) -> Forecast
```

### parse_forecast_artifact — REAL shape pinned from a live job (schema v1.1), adaptive fallback
The live `forecast.json` (confirmed against job `a37c1a67…`, captured in `tests/fixtures/forecast_real.json`):
```json
{"data": {"forecast_start": "...", "forecast_end": "...", "last_valid_data_index": "...",
  "forecast_horizon": 6,
  "forecast_series": {"2026-05-01": {"forecast": 62.9,
    "quantile_forecast": {"0.05": .., "0.10": .., "...": "..", "0.50": .., "...": "..", "0.90": .., "0.95": ..}}, ...}},
 "version": "1.1"}
```
- **Native (try first):** `point` = each month's `forecast`; `quantiles` p10/p50/p90 = the `"0.10"/"0.50"/"0.90"`
  levels of `quantile_forecast`; `soft_horizon` = `data.forecast_horizon`. Reads `forecast_series` under `data`
  (or top level). Dates coerced to `YYYY-MM-01`, values to float (non-finite skipped).
- **Fallback (drift resilience):** top-level `point|forecast|point_forecast|mean|values|prediction|p50|median`
  date→number maps, and `quantiles|intervals|percentiles` (or top-level `p10/p50/p90`) with subkey aliasing.
- If `p50` missing but `point` found → `quantiles["p50"]=point`; if `point` missing but `p50` found → `point=p50`.
  If neither found → raise `exceptions.ForecastArtifactSchemaError(list(artifact.keys()))` (loud, never mis-parse).
- **Drivers are NOT in `forecast.json`.** They come from `external_signals.json` (`{"data": {...}, "version": "1.1"}`,
  `data` empty when no drivers were used). `parse_external_signals(artifact) -> list[dict]` coerces `data`
  (dict-of-`{name:weight}` or list-of-dicts) via the shared driver coercer; the node fetches this artifact
  best-effort and attaches `.drivers` (a missing/empty artifact → `[]`, never sinks the forecast).

---

## nodes/score.py  (SPEC §8.6)  — uses numpy

`Forecast.series_ref` is `f"{primitive_id}::{market_iso}"`. Group forecasts by `market_iso`.

```python
async def asymmetry_score(state: CompassState, *, settings: Settings) -> dict[str, Any]
    # Per market: aggregate primitive forecasts weighted by primitive weight (from decomposition).
    #   Align p10/p50/p90 by horizon STEP index (sorted dates); weighted mean per step over primitives present.
    #   Merge drivers across primitives (weighted) for robustness.
    #   raw metrics: demand_slope=slope(p50), demand_convexity=convexity(p50),
    #   uncertainty=normalized_uncertainty(p10,p50,p90), driver_robustness=driver_robustness(merged_drivers).
    #   supply_density = state.supply.get(iso).
    # Across markets: min-max normalize slope and convexity (neutral=1.0 when all equal / single market).
    #   composite = composite(slope_n, convex_n, robustness, uncertainty, supply_density, settings.score_weights).
    # MarketScore stores RAW slope/convexity/uncertainty/robustness; composite uses normalized slope/convex.
    # Build Ranking(idea_id, ranked=sorted by composite desc, generated_at=datetime.now(UTC)).
    # returns {"ranking": ranking}

def slope(values: list[float]) -> float                 # OLS slope vs index 0..n-1 (numpy.polyfit deg 1); 0 if <2 pts
def convexity(values: list[float]) -> float             # mean of discrete 2nd differences; 0 if <3 pts
def normalized_uncertainty(p10: list[float], p50: list[float], p90: list[float]) -> float
    # mean over horizon of (p90-p10)/max(|p50|, 1e-9); 0 if p10/p90 unavailable
def driver_robustness(drivers: list[dict]) -> float     # 1 - HHI(normalized abs weights); 0.0 if 0/1 driver, ->1 if diffuse
def composite(slope_n: float, convex_n: float, robustness: float, uncertainty: float,
              supply_density: float | None, weights: ScoreWeights) -> float
    # base = w_slope*slope_n + w_convexity*convex_n + w_robustness*robustness - w_uncertainty*uncertainty
    # sd = supply_density if supply_density and supply_density>0 else 0.5
    # return base * (1.0 / sd**weights.supply_exponent)
```

---

## nodes/report.py  (SPEC §8.7)

```python
async def report(state: CompassState, *, settings: Settings) -> dict[str, Any]
    # build_report_json(state, settings) -> dict; render_markdown(report_json) -> str.
    # returns {"report_json": ..., "report_md": ..., "flags": state.flags}  (flags unchanged or with report notes)

def verdict_for(score: MarketScore, settings: Settings) -> tuple[str, str]
    # ("enter"/"wait"/"skip", rationale). Logic:
    #   enter  if composite_score >= enter_min_composite and demand_slope > 0 and uncertainty <= max_uncertainty_for_enter
    #   wait   if (composite_score >= wait_min_composite and demand_slope > 0) OR (demand_slope > 0 and uncertainty too high)
    #   skip   otherwise (flat/declining demand or low composite)
    # rationale references slope sign, uncertainty band width, driver_robustness (single-driver = fragile).
def build_report_json(state: CompassState, settings: Settings) -> dict
    # {idea_id, raw_text, generated_at, limitation:"v1 demand-only: supply stubbed at neutral 0.5",
    #  markets:[{market, label, verdict, composite_score, demand_slope, demand_convexity, uncertainty,
    #            driver_robustness, supply_density, p50_trajectory:{date:val}, p10_band, p90_band,
    #            top_drivers:[...], rationale, flags}],
    #  dropped_series:[...], flags:[...] }
def render_markdown(report_json: dict) -> str
    # readable report; H1 idea, prominent "⚠️ v1 demand-only" note, a ranked table (market | verdict | composite | slope | uncertainty),
    # then per-market sections with trajectory summary, top drivers, rationale, and flags. Plain GitHub markdown.
```

---

## graph.py  (SPEC §5)

```python
def build_graph(settings: Settings | None = None, *, sybilion=None, trends=None,
                anthropic=None, cache: DiskCache | None = None)
    # settings = settings or get_settings(); cache = cache or DiskCache(settings.cache_dir).
    # StateGraph(CompassState); add nodes wired via functools.partial:
    #   decompose(client=anthropic, cache), resolve(sybilion, cache), series_build(trends, cache),
    #   forecast(sybilion, cache), supply_estimate, asymmetry_score, report — each with settings=settings.
    # edges: START->decompose->resolve->series_build->forecast->supply_estimate->asymmetry_score->report->END.
    # return graph.compile().

async def run_pipeline(raw_text: str, *, settings: Settings | None = None,
                       sybilion=None, trends=None, anthropic=None, cache=None) -> CompassState
    # initial = CompassState(idea_id=make_idea_id(raw_text), raw_text=raw_text);
    # final = await build_graph(...).ainvoke(initial); return CompassState.model_validate(final).
```
LangGraph returns the merged state (often a dict) — coerce back to `CompassState` before returning.

---

## cli.py  (SPEC §10)  — Typer + Rich

```python
app = typer.Typer(add_completion=False, help="Demand Compass — idea in, ranked markets out.")

@app.command()
def run(idea: str, out: Path = <settings.report_dir>, fmt: str = "both",  # json|md|both
        max_markets: Optional[int] = None) -> None
    # load settings; verify required keys present (error cleanly listing which env vars are missing);
    # asyncio.run(run_pipeline(idea, settings=settings)); write reports/<idea_id>.json/.md via _write_reports;
    # print a Rich table of ranked markets (rank, market, verdict, composite, slope, p10-p90 band) + the v1-limitation note.
    # Catch BudgetExceededError / InsufficientCreditsError / ConfigError and print a clean message (non-zero exit).

@app.command("auth-check")
def auth_check() -> None    # SybilionClient.whoami -> print user_id, tier, balance (eur_cents/100). Needs SYBILION_API_KEY.

@app.command()
def catalog() -> None       # fetch_catalog via SybilionClient -> print region/category tables + appendix mismatches.

def _write_reports(state: CompassState, out_dir: Path, fmt: str) -> list[Path]
```
`compass = demand_compass.cli:app` is the console entry point (already in pyproject).

---

## Tests (tests/)  — network is always mocked; never hit live APIs

Use `pytest` (asyncio_mode=auto), `respx` for httpx, fakes for the Anthropic client.
Target files (one test module per area): `test_contracts.py`, `test_cache.py`, `test_catalog.py`,
`test_sybilion_validation.py`, `test_sybilion_client.py` (respx), `test_trends.py` (respx),
`test_decompose.py` (fake anthropic), `test_resolve.py`, `test_series.py`, `test_forecast.py`
(respx + a representative forecast.json fixture AND an alternative-shaped one to prove the adaptive parser),
`test_supply.py`, `test_score.py`, `test_report.py`, `test_graph_e2e.py` (full pipeline with all clients faked),
`test_cli.py` (typer.testing.CliRunner with run_pipeline monkeypatched).
End-to-end acceptance (SPEC §12): a faked run yields ≥3 ranked markets, each with p50 trajectory, p10/p90 band,
≥1 driver, and a verdict; the report text contains the demand-only limitation label.
