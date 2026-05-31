"""CLI tests (SPEC §10) — Typer ``CliRunner`` with the pipeline monkeypatched.

The ``run`` command's pipeline is replaced with a fake that returns a canned
final :class:`CompassState`, so these tests exercise the CLI's I/O + presentation
shell (env-key validation, report writing, table printing, error handling)
without any network, LLM, or forecast work.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

import demand_compass.cli as cli_module
from demand_compass.config import Settings
from demand_compass.contracts import (
    CompassState,
    DroppedSeries,
    MarketScore,
    Ranking,
)
from demand_compass.exceptions import (
    BudgetExceededError,
    ConfigError,
    InsufficientCreditsError,
)

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


# --------------------------------------------------------------------------- #
# Canned final state                                                           #
# --------------------------------------------------------------------------- #


def _market_entry(iso: str, label: str, verdict: str, composite: float, slope: float) -> dict[str, Any]:
    """One ``report_json["markets"]`` row with a trajectory, band, and drivers."""
    months = ["2025-07-01", "2025-08-01", "2025-09-01"]
    p50 = {m: round(0.4 + 0.01 * i, 4) for i, m in enumerate(months)}
    return {
        "market": iso,
        "label": label,
        "verdict": verdict,
        "composite_score": composite,
        "demand_slope": slope,
        "demand_convexity": 0.001,
        "uncertainty": 0.2,
        "driver_robustness": 0.7,
        "supply_density": 0.5,
        "p50_trajectory": p50,
        "p10_band": {m: v - 0.02 for m, v in p50.items()},
        "p90_band": {m: v + 0.02 for m, v in p50.items()},
        "top_drivers": [{"name": "Health", "weight": 0.4}],
        "rationale": f"{verdict} rationale for {label}",
        "flags": ["v1 demand-only: supply stubbed at neutral 0.5"],
    }


def _final_state() -> CompassState:
    """A populated terminal state mimicking a successful pipeline run."""
    ranked = [
        MarketScore(
            idea_id="idea_test123456",
            market_iso="US",
            demand_slope=0.012,
            demand_convexity=0.001,
            uncertainty=0.2,
            driver_robustness=0.7,
            supply_density=0.5,
            composite_score=0.61,
        ),
        MarketScore(
            idea_id="idea_test123456",
            market_iso="DE",
            demand_slope=0.008,
            demand_convexity=0.0005,
            uncertainty=0.3,
            driver_robustness=0.6,
            supply_density=0.5,
            composite_score=0.42,
        ),
        MarketScore(
            idea_id="idea_test123456",
            market_iso="NL",
            demand_slope=-0.002,
            demand_convexity=-0.0001,
            uncertainty=0.5,
            driver_robustness=0.3,
            supply_density=0.5,
            composite_score=0.18,
        ),
    ]
    ranking = Ranking(
        idea_id="idea_test123456",
        ranked=ranked,
        generated_at=datetime(2025, 6, 1, tzinfo=UTC),
    )
    report_json = {
        "idea_id": "idea_test123456",
        "raw_text": "an AI dream journal app",
        "generated_at": ranking.generated_at.isoformat(),
        "limitation": "v1 demand-only: supply stubbed at neutral 0.5",
        "markets": [
            _market_entry("US", "United States", "enter", 0.61, 0.012),
            _market_entry("DE", "Germany", "wait", 0.42, 0.008),
            _market_entry("NL", "Netherlands", "skip", 0.18, -0.002),
        ],
        "dropped_series": [],
        "flags": ["supply: v1 neutral stub (0.5) — ranking is demand-only"],
    }
    report_md = (
        "# Demand Compass — an AI dream journal app\n\n"
        "> ⚠️ **v1 demand-only: supply stubbed at neutral 0.5**\n"
    )
    return CompassState(
        idea_id="idea_test123456",
        raw_text="an AI dream journal app",
        ranking=ranking,
        report_json=report_json,
        report_md=report_md,
        dropped_series=[DroppedSeries(primitive_id="p", market_iso="AT", reason="too short", n_points=3)],
        flags=["supply: v1 neutral stub (0.5) — ranking is demand-only"],
    )


# --------------------------------------------------------------------------- #
# Fixtures                                                                      #
# --------------------------------------------------------------------------- #


@pytest.fixture
def configured_settings(tmp_path: Path) -> Settings:
    """Settings with all required keys present, caches/reports under tmp_path."""
    return Settings(
        _env_file=None,  # hermetic: ignore the developer's real .env
        anthropic_api_key="sk-anthropic",
        sybilion_api_key="sk-sybilion",
        apify_token="apify-token",
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )


def _patch_settings(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    """Make ``cli.get_settings()`` return ``settings``."""
    monkeypatch.setattr(cli_module, "get_settings", lambda: settings)


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch, state: CompassState | None = None, *, raises: Exception | None = None
) -> dict[str, Any]:
    """Replace ``cli.run_pipeline`` with a fake; record its call args.

    Returns a dict whose ``"calls"`` key collects ``(args, kwargs)`` for each
    invocation so tests can assert the CLI delegated correctly.
    """
    record: dict[str, Any] = {"calls": []}
    result_state = state if state is not None else _final_state()

    async def _fake_run_pipeline(*args: Any, **kwargs: Any) -> CompassState:
        record["calls"].append((args, kwargs))
        if raises is not None:
            raise raises
        return result_state

    monkeypatch.setattr(cli_module, "run_pipeline", _fake_run_pipeline)
    return record


# --------------------------------------------------------------------------- #
# run — happy path                                                             #
# --------------------------------------------------------------------------- #


def test_run_writes_reports_and_prints_table(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """run writes JSON+MD, prints the ranked table, and the v1 limitation note."""
    _patch_settings(monkeypatch, configured_settings)
    record = _patch_pipeline(monkeypatch)

    result = runner.invoke(cli_module.app, ["run", "an AI dream journal app"])

    assert result.exit_code == 0, result.output
    # Pipeline was invoked once with the idea text.
    assert len(record["calls"]) == 1
    args, kwargs = record["calls"][0]
    assert "an AI dream journal app" in args or kwargs.get("idea") == "an AI dream journal app"

    # Reports written to settings.report_dir (idea_id-named).
    report_dir = configured_settings.report_dir
    assert (report_dir / "idea_test123456.json").exists()
    assert (report_dir / "idea_test123456.md").exists()

    # Table + verdicts + limitation note printed.
    out = result.output
    assert "Ranked markets" in out
    assert "enter" in out
    assert "demand-only" in out


def test_run_prints_all_three_market_rows(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """All three markets (and their verdicts) appear in the printed table."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(monkeypatch)

    result = runner.invoke(cli_module.app, ["run", "an AI dream journal app"])
    assert result.exit_code == 0, result.output

    out = result.output
    for verdict in ("enter", "wait", "skip"):
        assert verdict in out
    # Market labels surface (United States may wrap; assert by ISO code instead).
    for iso in ("US", "DE", "NL"):
        assert iso in out


def test_run_respects_out_and_fmt_md_only(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings, tmp_path: Path
) -> None:
    """--out redirects output and --fmt md writes only the Markdown file."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(monkeypatch)

    out_dir = tmp_path / "custom-out"
    result = runner.invoke(
        cli_module.app,
        ["run", "an AI dream journal app", "--out", str(out_dir), "--fmt", "md"],
    )

    assert result.exit_code == 0, result.output
    assert (out_dir / "idea_test123456.md").exists()
    assert not (out_dir / "idea_test123456.json").exists()


def test_run_max_markets_limits_table_rows(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """--max-markets caps how many rows the printed table shows."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(monkeypatch)

    result = runner.invoke(
        cli_module.app, ["run", "an AI dream journal app", "--max-markets", "1"]
    )
    assert result.exit_code == 0, result.output
    # Only the top market (US/enter) shows; the skip verdict should be absent.
    assert "enter" in result.output
    assert "skip" not in result.output


# --------------------------------------------------------------------------- #
# run — error / validation paths                                              #
# --------------------------------------------------------------------------- #


def test_run_missing_env_keys_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run (default openai_oauth provider) exits non-zero naming the missing keys.

    The OAuth decompose provider uses the Codex CLI's ChatGPT session, so
    ANTHROPIC_API_KEY must NOT be demanded — only Sybilion + Apify.
    """
    incomplete = Settings(
        _env_file=None,  # hermetic: ignore the developer's real .env
        decompose_provider="openai_oauth",
        anthropic_api_key=None,
        sybilion_api_key=None,
        apify_token=None,
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )
    _patch_settings(monkeypatch, incomplete)
    # The pipeline must NOT be invoked when keys are missing.
    record = _patch_pipeline(monkeypatch)

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    out = result.output
    assert "SYBILION_API_KEY" in out
    assert "APIFY_TOKEN" in out
    # OAuth provider needs no Anthropic key, so it is not demanded.
    assert "ANTHROPIC_API_KEY" not in out
    # No spend / no pipeline call when keys are missing.
    assert record["calls"] == []


def test_run_anthropic_provider_requires_anthropic_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With decompose_provider=anthropic, a missing ANTHROPIC_API_KEY is reported."""
    settings = Settings(
        _env_file=None,  # hermetic: ignore the developer's real .env
        decompose_provider="anthropic",
        anthropic_api_key=None,
        sybilion_api_key="sk-sybilion",
        apify_token="apify-token",
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )
    _patch_settings(monkeypatch, settings)
    record = _patch_pipeline(monkeypatch)

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    assert "ANTHROPIC_API_KEY" in result.output
    assert record["calls"] == []


def test_run_dataforseo_source_requires_dataforseo_creds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With demand_source=dataforseo, the DataForSEO creds are required, not APIFY_TOKEN."""
    settings = Settings(
        _env_file=None,  # hermetic: ignore the developer's real .env (which now has creds)
        decompose_provider="openai_oauth",
        demand_source="dataforseo",
        sybilion_api_key="sk-sybilion",
        apify_token=None,
        dataforseo_login=None,
        dataforseo_password=None,
        dataforseo_auth_b64=None,
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )
    _patch_settings(monkeypatch, settings)
    record = _patch_pipeline(monkeypatch)

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    out = result.output
    assert "DATAFORSEO_LOGIN" in out
    assert "DATAFORSEO_PASSWORD" in out
    assert "APIFY_TOKEN" not in out  # not needed when the source is DataForSEO
    assert record["calls"] == []


def test_run_partial_missing_keys_lists_only_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only the unset keys are reported as missing."""
    partial = Settings(
        _env_file=None,  # hermetic: ignore the developer's real .env
        anthropic_api_key="sk-anthropic",
        sybilion_api_key=None,
        apify_token="apify-token",
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )
    _patch_settings(monkeypatch, partial)
    record = _patch_pipeline(monkeypatch)

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    out = result.output
    assert "SYBILION_API_KEY" in out
    assert "ANTHROPIC_API_KEY" not in out
    assert "APIFY_TOKEN" not in out
    assert record["calls"] == []


def test_run_invalid_fmt_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """An unsupported --fmt value exits non-zero with a clear message."""
    _patch_settings(monkeypatch, configured_settings)
    record = _patch_pipeline(monkeypatch)

    result = runner.invoke(
        cli_module.app, ["run", "an idea", "--fmt", "pdf"]
    )
    assert result.exit_code != 0
    assert "fmt" in result.output.lower()
    assert record["calls"] == []


def test_run_budget_exceeded_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """A BudgetExceededError is caught and surfaced cleanly (non-zero exit)."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(
        monkeypatch, raises=BudgetExceededError(30000, 24000, 30)
    )

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    out = result.output
    assert "30000" in out  # estimated credits surfaced
    assert "ceiling" in out.lower() or "24000" in out


def test_run_insufficient_credits_surfaces_top_up_link(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """A 402 InsufficientCreditsError surfaces the Stripe top-up link, no retry."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(
        monkeypatch,
        raises=InsufficientCreditsError(
            "out of credits", top_up_url="https://checkout.stripe.com/topup"
        ),
    )

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    out = result.output
    assert "credits" in out.lower()
    assert "https://checkout.stripe.com/topup" in out


def test_run_config_error_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """A ConfigError from the pipeline is caught and printed cleanly."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(monkeypatch, raises=ConfigError("bad config"))

    result = runner.invoke(cli_module.app, ["run", "an idea"])

    assert result.exit_code != 0
    assert "bad config" in result.output


def test_run_reports_dropped_series_count(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """The dropped-series count is surfaced to the user."""
    _patch_settings(monkeypatch, configured_settings)
    _patch_pipeline(monkeypatch)  # canned state has one dropped series

    result = runner.invoke(cli_module.app, ["run", "an idea"])
    assert result.exit_code == 0, result.output
    assert "dropped" in result.output.lower()


def test_run_empty_ranking_prints_no_markets_message(
    monkeypatch: pytest.MonkeyPatch, configured_settings: Settings
) -> None:
    """A state with no ranked markets prints a clear 'no markets' message."""
    _patch_settings(monkeypatch, configured_settings)
    empty_state = CompassState(
        idea_id="idea_empty",
        raw_text="an idea",
        report_json={
            "idea_id": "idea_empty",
            "raw_text": "an idea",
            "generated_at": None,
            "limitation": "v1 demand-only: supply stubbed at neutral 0.5",
            "markets": [],
            "dropped_series": [],
            "flags": [],
        },
        report_md="# Demand Compass\n\n> v1 demand-only\n",
    )
    _patch_pipeline(monkeypatch, state=empty_state)

    result = runner.invoke(cli_module.app, ["run", "an idea"])
    assert result.exit_code == 0, result.output
    assert "No markets" in result.output


# --------------------------------------------------------------------------- #
# config — redacted provider/source/creds + hints                             #
# --------------------------------------------------------------------------- #


def test_config_prints_provider_and_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`compass config` exits 0 and prints the active provider + demand source."""
    settings = Settings(
        _env_file=None,  # hermetic: ignore the developer's real .env
        decompose_provider="anthropic",
        demand_source="dataforseo",
        anthropic_api_key="sk-anthropic",
        sybilion_api_key="sk-sybilion",
        dataforseo_auth_b64="b64-token",
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )
    _patch_settings(monkeypatch, settings)

    result = runner.invoke(cli_module.app, ["config"])

    assert result.exit_code == 0, result.output
    out = result.output
    # Provider + demand source surfaced (the thing the user could not see).
    assert "anthropic" in out
    assert "dataforseo" in out
    # Redacted: the secret VALUE never appears, only its presence.
    assert "b64-token" not in out
    assert "sk-anthropic" not in out
    # A clean config -> no spurious hint section.
    assert "No configuration issues" in out


def test_config_highlights_dataforseo_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`compass config` surfaces the DEMAND_SOURCE=dataforseo nudge when applicable."""
    settings = Settings(
        _env_file=None,  # hermetic
        decompose_provider="openai_oauth",
        demand_source="google_trends",
        sybilion_api_key="sk-sybilion",
        apify_token="apify-token",
        dataforseo_login="user",
        dataforseo_password="pass",
        cache_dir=tmp_path / "cache",
        report_dir=tmp_path / "reports",
    )
    _patch_settings(monkeypatch, settings)

    result = runner.invoke(cli_module.app, ["config"])

    assert result.exit_code == 0, result.output
    # Strip ANSI styling: Rich color-highlights tokens (under CliRunner's faux
    # terminal) which would otherwise split the literal "DEMAND_SOURCE=dataforseo".
    out = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "google_trends" in out
    # The actionable hint points the user at the reliable per-country source.
    assert "DEMAND_SOURCE=dataforseo" in out
    # Secrets stay redacted even when present — only the boolean is shown.
    assert "user" not in out
    assert "pass" not in out


# --------------------------------------------------------------------------- #
# help / smoke                                                                 #
# --------------------------------------------------------------------------- #


def test_app_help_lists_commands() -> None:
    """The Typer app exposes run, auth-check, and catalog commands."""
    result = runner.invoke(cli_module.app, ["--help"])
    assert result.exit_code == 0
    out = result.output
    assert "run" in out
    assert "config" in out
    assert "auth-check" in out
    assert "catalog" in out
