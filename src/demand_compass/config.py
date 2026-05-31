"""Runtime configuration (SPEC §4 locked constants + tunable weights/thresholds).

Loaded from environment / a local ``.env`` via pydantic-settings. Field names map
case-insensitively to env vars (e.g. ``sybilion_api_key`` <- ``SYBILION_API_KEY``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ScoreWeights(BaseModel):
    """Weights for the composite asymmetry score (SPEC §8.6).

    Composite is a weighted sum of normalized rewards, divided by supply density.
    """

    w_slope: float = 0.4
    w_convexity: float = 0.25
    w_robustness: float = 0.2
    w_uncertainty: float = 0.15  # penalty weight (subtracted)
    supply_exponent: float = 1.0  # composite multiplied by (1 / supply_density**exponent)


class VerdictThresholds(BaseModel):
    """Cut points that turn a composite score into enter / wait / skip (SPEC §8.7)."""

    enter_min_composite: float = 0.55
    wait_min_composite: float = 0.35
    max_uncertainty_for_enter: float = 0.6  # too noisy to commit -> downgrade enter to wait


class Settings(BaseSettings):
    """Process-wide settings. Construct via :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Secrets ---
    anthropic_api_key: str | None = None
    google_api_key: str | None = None
    sybilion_api_key: str | None = None
    apify_token: str | None = None
    dataforseo_login: str | None = None
    dataforseo_password: str | None = None
    # Alternative to login/password: the ready-made Base64 of "login:password" that
    # the DataForSEO dashboard shows for the `Authorization: Basic <...>` header.
    dataforseo_auth_b64: str | None = None

    # --- Demand source (series-build) ---
    # "google_trends": Apify Google Trends actor (relative 0-100 index).
    # "dataforseo": DataForSEO Labs historical_search_volume (absolute monthly volume,
    #   true per-country for all markets) — the recommended per-country primary.
    # "mock": Generate synthetic demand data (no network/credits required).
    demand_source: Literal["google_trends", "dataforseo", "mock"] = "google_trends"
    dataforseo_base_url: str = "https://api.dataforseo.com"

    # --- Decompose LLM ---
    # "openai_oauth": run decompose through the Codex CLI's ChatGPT OAuth session
    #   (no API key; uses the local `codex` login). "anthropic": Anthropic API key.
    #   "bedrock": AWS Bedrock via the Lambda's IAM role (no key; boto3 creds).
    #   "google": Google Gemini API (needs GOOGLE_API_KEY).
    decompose_provider: Literal["openai_oauth", "anthropic", "bedrock", "google"] = "openai_oauth"

    # OpenAI-via-Codex (decompose_provider == "openai_oauth")
    codex_bin: str = "codex"  # path/name of the Codex CLI binary
    codex_timeout_seconds: float = 180.0
    openai_model: str | None = None  # None -> Codex's configured default (e.g. gpt-5.5)

    # Anthropic (decompose_provider == "anthropic")
    decompose_model: str = "claude-sonnet-4-6"
    decompose_max_tokens: int = 2048
    decompose_temperature: float = 0.0  # deterministic -> reproducible decomposition

    # Google Gemini (decompose_provider == "google")
    google_model: str = "gemini-3.5-flash"

    # AWS Bedrock (decompose_provider == "bedrock")
    # Bedrock model id; the user must enable model access for it in the AWS console.
    bedrock_model: str = "us.anthropic.claude-sonnet-4-5-20251001-v1:0"
    # AWS region for the Bedrock runtime. None -> the AWS_REGION env var (Lambda
    # provides it); credentials come from the execution role, never a key.
    aws_region: str | None = None

    # --- Sybilion (SPEC §9) ---
    sybilion_base_url: str = "https://api.sybilion.dev"

    # --- Forecast parameters (SPEC §4.4 locked constants) ---
    pipeline_version: str = "v1"
    frequency: str = "monthly"
    soft_horizon: int = 6
    backtest: bool = False
    recency_factor: float = 0.5
    filters_limit: int = 1000
    min_series_points: int = 60

    # --- Apify Google Trends (SPEC §6) ---
    apify_base_url: str = "https://api.apify.com"
    apify_trends_actor: str = "apify/google-trends-scraper"
    # Actor `timeRange` value. "all" == "2004 - present" with MONTHLY output frequency
    # (the only range that yields full-history monthly points for the >=60 floor).
    trends_timeframe: str = "all"
    # Max concurrent Apify actor runs in flight (avoids per-account run-concurrency
    # limits / 429s when a basket fans out across many keywords).
    apify_max_concurrency: int = 2
    # Per-run actor memory (MB). The free tier caps TOTAL actor memory at 8192MB and
    # the actor defaults to 4096MB/run (so only ~2 run concurrently). 1024MB runs a
    # single search term fine and lets ~5 run within budget. None = actor default.
    apify_actor_memory_mb: int | None = 2048
    # Cap keywords pulled per (primitive x market) basket — bounds Apify cost/time.
    max_keywords_per_basket: int = 4

    # --- Concurrency & budget (SPEC §8.4) ---
    max_concurrent_forecast_jobs: int = 3  # Sybilion tier cap (3/5/10 by tier)
    credits_per_job: int = 1000
    credit_ceiling: int = 24000  # abort if n_primitives * n_markets * 1000 exceeds this
    # Poll cadence (seconds) between forecast status checks. Ramps from a tight start
    # — so a fast job (~40-60s) is detected within seconds instead of waiting a full
    # 30s — out to longer gaps for slow jobs. Polling is a cheap GET (no submit-rate
    # limit). Tune via POLL_BACKOFF_SECONDS='[...]'.
    poll_backoff_seconds: tuple[float, ...] = (5.0, 5.0, 10.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 120.0)
    poll_timeout_seconds: float = 1800.0

    # --- Scoring / reporting (SPEC §8.6/§8.7) ---
    score_weights: ScoreWeights = Field(default_factory=ScoreWeights)
    verdict_thresholds: VerdictThresholds = Field(default_factory=VerdictThresholds)
    # How many trailing months of aggregated input demand HISTORY each market's
    # report carries (for the per-market forecast fan chart: history line flowing
    # into the forecast fan). Trimmed to the last `history_months` calendar months.
    history_months: int = 24

    # --- v1 supply stub (SPEC §8.5) ---
    neutral_supply_density: float = 0.5

    # --- Cache & output ---
    cache_dir: Path = Path(".compass_cache")
    report_dir: Path = Path("reports")

    # --- Logging ---
    # DEBUG | INFO | WARNING | ERROR
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide settings (cached)."""
    return Settings()
