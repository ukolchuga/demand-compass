"""Exception hierarchy for Demand Compass."""

from __future__ import annotations


class CompassError(Exception):
    """Base class for all Demand Compass errors."""


class ConfigError(CompassError):
    """Missing or invalid configuration (e.g. an unset required API key)."""


class DecomposeError(CompassError):
    """The decompose stage produced output that does not satisfy the contract."""


class CodexError(CompassError):
    """The Codex CLI (OpenAI ChatGPT-OAuth backend) failed during a decompose call.

    Raised when the ``codex exec`` subprocess is missing, times out, exits non-zero,
    or returns output that is not the expected JSON.
    """


class DemandSourceError(CompassError):
    """A demand-source pull failed (base for Google Trends, DataForSEO, ...)."""


class TrendsError(DemandSourceError):
    """A Google Trends / Apify pull failed."""


class DataForSEOError(DemandSourceError):
    """A DataForSEO API request failed (HTTP error or non-OK task status)."""


class SeriesTooShortError(CompassError):
    """A built series has fewer than the required minimum monthly points."""

    def __init__(self, primitive_id: str, market_iso: str, n_points: int, minimum: int) -> None:
        self.primitive_id = primitive_id
        self.market_iso = market_iso
        self.n_points = n_points
        self.minimum = minimum
        super().__init__(
            f"series {primitive_id} x {market_iso} has {n_points} points (< {minimum} required)"
        )


class ForecastValidationError(CompassError):
    """A forecast payload failed local validation before submission.

    ``details`` mirrors Sybilion's ValidationErrorResponse: a list of
    ``{"field": ..., "message": ...}`` dicts.
    """

    def __init__(self, details: list[dict[str, str]]) -> None:
        self.details = details
        msg = "; ".join(f"{d.get('field')}: {d.get('message')}" for d in details)
        super().__init__(f"forecast payload failed validation: {msg}")


class InsufficientCreditsError(CompassError):
    """HTTP 402 from Sybilion. Surfaces the top-up link instead of retrying."""

    def __init__(self, message: str, top_up_url: str | None = None) -> None:
        self.top_up_url = top_up_url
        super().__init__(message)


class BudgetExceededError(CompassError):
    """The run's estimated credit cost exceeds the configured ceiling."""

    def __init__(self, estimated_credits: int, ceiling: int, n_jobs: int) -> None:
        self.estimated_credits = estimated_credits
        self.ceiling = ceiling
        self.n_jobs = n_jobs
        super().__init__(
            f"estimated {estimated_credits} credits for {n_jobs} forecast jobs "
            f"exceeds ceiling {ceiling}; aborting before any spend"
        )


class ForecastJobError(CompassError):
    """A forecast job ended in a failed/canceled state, or its artifact was unparseable."""


class ForecastArtifactSchemaError(ForecastJobError):
    """forecast.json could not be mapped onto the expected shape.

    Carries the artifact's actual top-level keys so the real schema can be pinned
    from a single live run.
    """

    def __init__(self, top_level_keys: list[str]) -> None:
        self.top_level_keys = top_level_keys
        super().__init__(
            "could not locate a point-forecast series in forecast.json; "
            f"actual top-level keys = {top_level_keys}"
        )
