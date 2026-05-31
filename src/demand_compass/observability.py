"""Observability helpers: logging setup + redacted config surfacing.

The pipeline can fail *silently* — a run on the default ``google_trends`` (Apify)
source can return empty baskets for every series, leaving the user unable to see
which source/provider/model was active or *why* the baskets were empty. This
module closes that gap without changing pipeline behaviour:

* :func:`configure_logging` attaches a single concise stderr handler to the
  ``demand_compass`` logger (idempotent; safe to call repeatedly). It is the *only*
  place logging is configured — modules merely ``log = logging.getLogger(__name__)``
  and never configure handlers at import time (libraries must not).
* :func:`effective_config` returns a **redacted** summary of the active
  provider/model/source plus creds-present booleans (never secret values), so a run
  can announce what it is actually using.
* :func:`config_hints` turns that config into actionable, human-readable hints —
  e.g. nudging the user off the flaky free-tier Apify source when reliable
  DataForSEO credentials are already present.

Nothing here logs a secret value: only *presence* booleans and non-secret names
(model ids, source/provider, region) are ever emitted.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from demand_compass.config import get_settings

if TYPE_CHECKING:
    from demand_compass.config import Settings

__all__ = ["configure_logging", "effective_config", "config_hints"]

#: Root logger name for the package. Every module logs through a child of this
#: (``logging.getLogger(__name__)``), so configuring this one handler reaches all.
ROOT_LOGGER_NAME = "demand_compass"

#: Sentinel attribute marking our handler on the root logger, so repeated
#: :func:`configure_logging` calls re-use (and re-level) it instead of stacking
#: duplicate handlers.
_HANDLER_TAG = "_demand_compass_handler"

#: Concise single-line format: ``LEVEL module: message`` (no timestamps — this is a
#: short-lived CLI/Lambda run, not a long-running service).
_LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"


def configure_logging(verbose: bool = False, level: str | None = None) -> None:
    """Attach a single concise stderr handler to the ``demand_compass`` logger.

    Idempotent: a marked :class:`logging.StreamHandler` is created on first call and
    re-used (and re-levelled) on subsequent calls, so this is safe to invoke
    repeatedly without stacking duplicate handlers. ``propagate`` is disabled so the
    package's records do not also hit the (unconfigured) root logger.

    Level resolution, in order of precedence:

    1. An explicit ``level`` name (e.g. ``"DEBUG"``, ``"info"``) — case-insensitive.
    2. ``LOG_LEVEL`` from settings (defaults to ``INFO`` in config.py).
    3. ``verbose=True`` -> ``INFO`` (the stage-by-stage trace).
    4. Otherwise -> ``WARNING``.

    Args:
        verbose: When ``True`` and no explicit ``level`` resolves, log at ``INFO``.
        level: Optional explicit level name; overrides ``verbose`` when recognised.
    """
    settings = get_settings()
    log_level = level or settings.log_level
    resolved = _resolve_level(verbose=verbose, level=log_level)

    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(resolved)
    # Keep our records off the unconfigured root logger (avoids double output).
    logger.propagate = False

    handler = _find_handler(logger)
    if handler is None:
        handler = logging.StreamHandler()  # defaults to sys.stderr
        setattr(handler, _HANDLER_TAG, True)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
    handler.setLevel(resolved)


def _resolve_level(*, verbose: bool, level: str | None) -> int:
    """Resolve the numeric log level from an explicit name or the verbose default.

    Args:
        verbose: The verbose flag (``INFO`` when set, else ``WARNING``).
        level: Optional explicit level name; used when it names a real level.

    Returns:
        A numeric :mod:`logging` level.
    """
    if level is not None:
        named = logging.getLevelName(level.strip().upper())
        if isinstance(named, int):
            return named
    return logging.DEBUG if verbose else logging.WARNING


def _find_handler(logger: logging.Logger) -> logging.Handler | None:
    """Return our tagged handler already attached to ``logger``, or ``None``."""
    for handler in logger.handlers:
        if getattr(handler, _HANDLER_TAG, False):
            return handler
    return None


def _has_dataforseo_creds(settings: Settings) -> bool:
    """True if DataForSEO can authenticate: a Base64 token OR login+password."""
    return bool(settings.dataforseo_auth_b64) or (
        bool(settings.dataforseo_login) and bool(settings.dataforseo_password)
    )


def _active_model(settings: Settings) -> str:
    """Return the non-secret model id for the active decompose provider.

    Args:
        settings: The loaded process settings.

    Returns:
        ``openai_model`` for ``openai_oauth`` (``"<codex default>"`` when unset),
        ``bedrock_model`` for ``bedrock``, ``google_model`` for ``google``,
        else the Anthropic ``decompose_model``.
    """
    if settings.decompose_provider == "openai_oauth":
        return settings.openai_model or "<codex default>"
    if settings.decompose_provider == "bedrock":
        return settings.bedrock_model
    if settings.decompose_provider == "google":
        return settings.google_model
    return settings.decompose_model


def effective_config(settings: Settings) -> dict[str, str]:
    """Return a redacted, human-readable summary of the active configuration.

    Surfaces *what the run is using* — decompose provider, the active model id, the
    demand source — plus creds-*presence* booleans (rendered ``"true"``/``"false"``).
    No secret value is ever included: only names and presence flags.

    Args:
        settings: The loaded process settings.

    Returns:
        A flat ``str -> str`` mapping suitable for logging or display, with keys:
        ``decompose_provider``, ``model``, ``demand_source``, and the presence flags
        ``creds.sybilion``, ``creds.dataforseo``, ``creds.apify``, ``creds.anthropic``,
        ``creds.google``, ``creds.bedrock_region``.
    """
    return {
        "decompose_provider": settings.decompose_provider,
        "model": _active_model(settings),
        "demand_source": settings.demand_source,
        "creds.sybilion": _flag(settings.sybilion_api_key),
        "creds.dataforseo": _flag(_has_dataforseo_creds(settings)),
        "creds.apify": _flag(settings.apify_token),
        "creds.anthropic": _flag(settings.anthropic_api_key),
        "creds.google": _flag(settings.google_api_key),
        "creds.bedrock_region": _flag(settings.aws_region),
    }


def _flag(value: object) -> str:
    """Render presence of ``value`` as ``"true"``/``"false"`` (never the value)."""
    return "true" if bool(value) else "false"


def config_hints(settings: Settings) -> list[str]:
    """Return actionable hints about the active source/provider configuration.

    These explain likely causes of opaque failures (e.g. empty Apify baskets) and
    point at the fix, so the problem is visible without needing ``-v``. Hints never
    contain secret values.

    Detected situations:

    * ``demand_source == "google_trends"`` while reliable DataForSEO creds are present
      — nudge the user to the per-country DataForSEO source.
    * The active demand source is missing its required credential.
    * The active decompose provider is missing its required credential.

    Args:
        settings: The loaded process settings.

    Returns:
        Zero or more hint strings, in priority order (most-likely-cause first).
    """
    hints: list[str] = []

    # Most-likely cause of the opaque "empty baskets everywhere" failure: the default
    # flaky Apify source is active even though the reliable DataForSEO source is ready.
    if settings.demand_source == "google_trends" and _has_dataforseo_creds(settings):
        hints.append(
            "demand_source=google_trends (Apify, flaky on free tier) but DataForSEO "
            "creds are set — set DEMAND_SOURCE=dataforseo for the reliable "
            "per-country source"
        )

    # Active demand source missing its credential.
    if settings.demand_source == "google_trends" and not settings.apify_token:
        hints.append(
            "demand_source=google_trends but APIFY_TOKEN is not set — the Trends pull "
            "cannot authenticate; set APIFY_TOKEN or switch DEMAND_SOURCE=dataforseo"
        )
    elif settings.demand_source == "dataforseo" and not _has_dataforseo_creds(settings):
        hints.append(
            "demand_source=dataforseo but no DataForSEO creds are set — set "
            "DATAFORSEO_AUTH_B64 (or DATAFORSEO_LOGIN + DATAFORSEO_PASSWORD)"
        )

    # Active decompose provider missing its credential.
    if settings.decompose_provider == "anthropic" and not settings.anthropic_api_key:
        hints.append(
            "decompose_provider=anthropic but ANTHROPIC_API_KEY is not set — set it or "
            "switch DECOMPOSE_PROVIDER to openai_oauth/bedrock"
        )
    elif settings.decompose_provider == "bedrock" and not (settings.aws_region or os.getenv("AWS_REGION")):
        hints.append(
            "decompose_provider=bedrock but no AWS region is set — set AWS_REGION (or "
            "Settings.aws_region) so the Bedrock runtime client can be built"
        )
    elif settings.decompose_provider == "google" and not settings.google_api_key:
        hints.append(
            "decompose_provider=google but GOOGLE_API_KEY is not set — set it or "
            "switch DECOMPOSE_PROVIDER to anthropic/openai_oauth"
        )

    return hints
