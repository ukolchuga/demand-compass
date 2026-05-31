"""Tests for the observability module (logging setup + redacted config surfacing).

These tests close the diagnosability gap: a run on the default ``google_trends``
(Apify) source could return empty baskets for every series with no visible reason,
leaving the user unable to see which source/provider/model was active or *why*.

Coverage:

* :func:`observability.effective_config` — redacted (NO secret values), surfaces the
  active provider/model/source plus creds-present booleans.
* :func:`observability.config_hints` — actionable hints: ``google_trends`` while
  DataForSEO creds are present nudges to ``DEMAND_SOURCE=dataforseo``; a clean config
  emits no spurious hint; a missing required cred is called out.
* :func:`observability.configure_logging` — idempotent, sets the ``demand_compass``
  logger level, attaches a single stderr handler, and ``-v``/explicit level resolve.

All settings are built with ``Settings(_env_file=None, ...)`` so the developer's real
``.env`` never leaks in (hermetic + deterministic).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from demand_compass import observability as obs
from demand_compass.config import Settings

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = "demand_compass"


# --------------------------------------------------------------------------- #
# Settings helpers (hermetic; never read the real .env)                        #
# --------------------------------------------------------------------------- #


def _settings(**overrides: object) -> Settings:
    """Hermetic Settings: ignore the developer's real .env, apply overrides."""
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


@pytest.fixture
def restore_logger() -> Iterator[None]:
    """Give each test a clean ``demand_compass`` logger, then restore the original.

    ``configure_logging`` mutates a process-global logger (handlers, level,
    propagate); other test modules (e.g. the CLI tests under ``CliRunner``, which
    redirect ``sys.stderr``) leave a leaked, stream-captured handler behind. This
    fixture both:

    * clears that pre-existing state at *setup* so each test starts from a known,
      handler-free logger (deterministic regardless of test ordering), and
    * restores the original state at teardown so the mutation never leaks onward.
    """
    logger = logging.getLogger(ROOT)
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    # Clean slate: no leaked handlers from sibling test modules.
    logger.handlers = []
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
    try:
        yield
    finally:
        logger.handlers = saved_handlers
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate


# --------------------------------------------------------------------------- #
# effective_config — redacted, no secret values                               #
# --------------------------------------------------------------------------- #


def test_effective_config_includes_provider_source_model() -> None:
    """The summary surfaces the active provider, demand source, and model id."""
    settings = _settings(
        decompose_provider="anthropic",
        decompose_model="claude-sonnet-4-6",
        demand_source="google_trends",
    )
    effective = obs.effective_config(settings)

    assert effective["decompose_provider"] == "anthropic"
    assert effective["demand_source"] == "google_trends"
    assert effective["model"] == "claude-sonnet-4-6"


def test_effective_config_model_follows_provider() -> None:
    """The reported model follows the active decompose provider."""
    bedrock = obs.effective_config(
        _settings(decompose_provider="bedrock", bedrock_model="anthropic.my-bedrock-model")
    )
    assert bedrock["model"] == "anthropic.my-bedrock-model"

    openai = obs.effective_config(
        _settings(decompose_provider="openai_oauth", openai_model="gpt-5.5")
    )
    assert openai["model"] == "gpt-5.5"

    anthropic = obs.effective_config(
        _settings(decompose_provider="anthropic", decompose_model="claude-x")
    )
    assert anthropic["model"] == "claude-x"


def test_effective_config_includes_creds_present_booleans() -> None:
    """Every required cred is reported as a present/absent boolean string."""
    effective = obs.effective_config(
        _settings(
            sybilion_api_key="sk-syb",
            apify_token="apify-tok",
            anthropic_api_key="sk-anthropic",
            dataforseo_auth_b64="b64",
            aws_region="eu-west-1",
        )
    )
    assert effective["creds.sybilion"] == "true"
    assert effective["creds.apify"] == "true"
    assert effective["creds.anthropic"] == "true"
    assert effective["creds.dataforseo"] == "true"
    assert effective["creds.bedrock_region"] == "true"


def test_effective_config_creds_false_when_absent() -> None:
    """Absent creds are reported false (not raised, not the value)."""
    effective = obs.effective_config(_settings())
    assert effective["creds.sybilion"] == "false"
    assert effective["creds.apify"] == "false"
    assert effective["creds.anthropic"] == "false"
    assert effective["creds.dataforseo"] == "false"
    assert effective["creds.bedrock_region"] == "false"


def test_effective_config_dataforseo_login_password_counts_as_present() -> None:
    """DataForSEO is present via login+password as well as the Base64 token."""
    via_pair = obs.effective_config(
        _settings(dataforseo_login="user", dataforseo_password="pass")
    )
    assert via_pair["creds.dataforseo"] == "true"

    # login alone is NOT sufficient.
    login_only = obs.effective_config(_settings(dataforseo_login="user"))
    assert login_only["creds.dataforseo"] == "false"


def test_effective_config_never_leaks_secret_values() -> None:
    """No secret VALUE ever appears in the redacted summary — only booleans/names."""
    secrets = {
        "sybilion_api_key": "SYB-SECRET-1234",
        "apify_token": "APIFY-SECRET-5678",
        "anthropic_api_key": "ANTHROPIC-SECRET-9999",
        "dataforseo_login": "DF-LOGIN-SECRET",
        "dataforseo_password": "DF-PASSWORD-SECRET",
        "dataforseo_auth_b64": "DF-B64-SECRET",
    }
    settings = _settings(**secrets)
    effective = obs.effective_config(settings)

    blob = " ".join(f"{k}={v}" for k, v in effective.items())
    for secret_value in secrets.values():
        assert secret_value not in blob
    # Sanity: the redacted booleans ARE present.
    assert effective["creds.sybilion"] == "true"
    assert effective["creds.dataforseo"] == "true"


def test_effective_config_values_are_all_strings() -> None:
    """The mapping is a flat str -> str dict, suitable for display/logging."""
    effective = obs.effective_config(_settings())
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in effective.items())


# --------------------------------------------------------------------------- #
# config_hints — actionable, points off the flaky source                      #
# --------------------------------------------------------------------------- #


def test_hint_google_trends_with_dataforseo_creds_nudges_dataforseo() -> None:
    """google_trends + DataForSEO creds -> a hint naming DEMAND_SOURCE=dataforseo."""
    settings = _settings(
        demand_source="google_trends",
        apify_token="apify-tok",  # the active source IS authenticated...
        dataforseo_login="user",  # ...but the reliable source is ready and unused.
        dataforseo_password="pass",
    )
    hints = obs.config_hints(settings)

    assert any("DEMAND_SOURCE=dataforseo" in h for h in hints), hints
    # The hint explains WHY (flaky free-tier Apify) so it is not opaque.
    nudge = next(h for h in hints if "DEMAND_SOURCE=dataforseo" in h)
    assert "google_trends" in nudge
    assert "flaky" in nudge.lower()


def test_hint_google_trends_with_auth_b64_creds_nudges_dataforseo() -> None:
    """The DataForSEO Base64 token alone also triggers the nudge."""
    settings = _settings(
        demand_source="google_trends",
        apify_token="apify-tok",
        dataforseo_auth_b64="b64-token",
    )
    assert any("DEMAND_SOURCE=dataforseo" in h for h in obs.config_hints(settings))


def test_no_spurious_hint_on_clean_config() -> None:
    """A clean config (dataforseo source + creds, oauth provider) yields no hints."""
    settings = _settings(
        demand_source="dataforseo",
        dataforseo_auth_b64="b64-token",
        decompose_provider="openai_oauth",
    )
    assert obs.config_hints(settings) == []


def test_no_dataforseo_nudge_when_no_dataforseo_creds() -> None:
    """google_trends without DataForSEO creds must NOT suggest switching to it."""
    settings = _settings(
        demand_source="google_trends",
        apify_token="apify-tok",  # active source authenticated; nothing to fix.
    )
    assert not any("DEMAND_SOURCE=dataforseo" in h for h in obs.config_hints(settings))


def test_hint_google_trends_missing_apify_token() -> None:
    """google_trends without APIFY_TOKEN is called out as unable to authenticate."""
    settings = _settings(demand_source="google_trends", apify_token=None)
    hints = obs.config_hints(settings)
    assert any("APIFY_TOKEN" in h for h in hints), hints


def test_hint_dataforseo_source_missing_creds() -> None:
    """demand_source=dataforseo with no creds is called out, naming the env vars."""
    settings = _settings(
        demand_source="dataforseo",
        dataforseo_login=None,
        dataforseo_password=None,
        dataforseo_auth_b64=None,
    )
    hints = obs.config_hints(settings)
    assert any("DATAFORSEO_AUTH_B64" in h for h in hints), hints


def test_hint_anthropic_provider_missing_key() -> None:
    """decompose_provider=anthropic without ANTHROPIC_API_KEY is called out."""
    settings = _settings(
        demand_source="dataforseo",
        dataforseo_auth_b64="b64",  # keep the source clean to isolate the provider hint
        decompose_provider="anthropic",
        anthropic_api_key=None,
    )
    hints = obs.config_hints(settings)
    assert any("ANTHROPIC_API_KEY" in h for h in hints), hints


def test_hints_never_contain_secret_values() -> None:
    """Even when creds are set, no secret VALUE leaks into a hint string."""
    settings = _settings(
        demand_source="google_trends",
        apify_token="APIFY-SECRET",
        dataforseo_login="DF-LOGIN-SECRET",
        dataforseo_password="DF-PASSWORD-SECRET",
    )
    blob = " ".join(obs.config_hints(settings))
    for secret in ("APIFY-SECRET", "DF-LOGIN-SECRET", "DF-PASSWORD-SECRET"):
        assert secret not in blob


# --------------------------------------------------------------------------- #
# configure_logging — idempotent, sets the level, single stderr handler        #
# --------------------------------------------------------------------------- #


def test_configure_logging_default_level_warning(restore_logger: None) -> None:
    """Default (no verbose, no explicit level) sets the logger to WARNING."""
    obs.configure_logging()
    assert logging.getLogger(ROOT).level == logging.WARNING


def test_configure_logging_verbose_is_info(restore_logger: None) -> None:
    """verbose=True widens the demand_compass logger to INFO."""
    obs.configure_logging(verbose=True)
    assert logging.getLogger(ROOT).level == logging.INFO


def test_configure_logging_explicit_level_overrides_verbose(restore_logger: None) -> None:
    """An explicit level name overrides the verbose default (case-insensitive)."""
    obs.configure_logging(verbose=True, level="error")
    assert logging.getLogger(ROOT).level == logging.ERROR

    obs.configure_logging(verbose=False, level="DEBUG")
    assert logging.getLogger(ROOT).level == logging.DEBUG


def test_configure_logging_is_idempotent(restore_logger: None) -> None:
    """Repeated calls do NOT stack duplicate handlers on the logger."""
    logger = logging.getLogger(ROOT)
    obs.configure_logging()
    obs.configure_logging()
    obs.configure_logging(verbose=True)

    our_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
    assert len(our_handlers) == 1


def test_configure_logging_attaches_single_stderr_handler(restore_logger: None) -> None:
    """A single concise StreamHandler writing to stderr is attached."""
    import sys

    logger = logging.getLogger(ROOT)
    obs.configure_logging()

    handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
    assert len(handlers) == 1
    handler = handlers[0]
    # StreamHandler defaults to sys.stderr.
    assert handler.stream is sys.stderr
    # The level tracks the resolved level too.
    assert handler.level == logging.WARNING


def test_configure_logging_disables_propagation(restore_logger: None) -> None:
    """Records do not also hit the (unconfigured) root logger -> no double output."""
    obs.configure_logging()
    assert logging.getLogger(ROOT).propagate is False


def test_configure_logging_does_not_touch_root_logger(restore_logger: None) -> None:
    """Libraries must not configure the stdlib root logger at import/call time."""
    root_handlers_before = list(logging.getLogger().handlers)
    obs.configure_logging()
    assert logging.getLogger().handlers == root_handlers_before
