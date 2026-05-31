"""Sybilion forecasting API client (SPEC §9; contract in docs/sybilion-openapi.yaml).

Wraps the async Sybilion REST API: catalog discovery, account snapshot, and the
asynchronous forecast lifecycle (submit -> poll -> download ``forecast.json``).

Design notes:
- All requests go to ``{base_url}/api/v1/...`` with ``Authorization: Bearer <api_key>``.
- The client manages its own :class:`httpx.AsyncClient` only when one is *not*
  injected; an injected client is used directly and never closed here.
- ``validate_forecast_data`` is a **local** client-side validator — there is no
  ``/validate`` endpoint. It mirrors the constraints in INTERFACES.md / SPEC §9 so
  invalid series are skipped before any credit is ever spent.
- HTTP 402 maps to :class:`InsufficientCreditsError` and is **never** retried;
  422 maps to :class:`ForecastValidationError`; other non-2xx map to
  :class:`CompassError` with the status and a body snippet.
"""

from __future__ import annotations

import asyncio
import math
from datetime import date
from typing import TYPE_CHECKING, Any, TypeGuard

import httpx
from pydantic import BaseModel, Field

from demand_compass import exceptions
from demand_compass.contracts import (
    next_month,
    parse_month_key,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from demand_compass.config import Settings
    from demand_compass.contracts import DemandSeries

# --------------------------------------------------------------------------- #
# Result / status models                                                      #
# --------------------------------------------------------------------------- #


class SubmitResult(BaseModel):
    """Outcome of ``POST /api/v1/forecasts`` (a 202 job acceptance)."""

    job_id: str
    poll_url: str | None = None
    run_id: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class JobStatus(BaseModel):
    """Status snapshot of a forecast job from ``GET /api/v1/forecasts/{id}``."""

    job_id: str
    status: str  # queued | running | completed | failed | canceled
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    pipeline_error: dict[str, Any] | None = None
    settled: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        """True once the job has reached a final lifecycle state."""
        return self.status in {"completed", "failed", "canceled"}

    @property
    def artifact_names(self) -> list[str]:
        """Names of the downloadable output files (e.g. ``"forecast.json"``)."""
        names: list[str] = []
        for art in self.artifacts:
            name = art.get("name")
            if isinstance(name, str) and name:
                names.append(name)
        return names


# --------------------------------------------------------------------------- #
# Payload assembly                                                            #
# --------------------------------------------------------------------------- #

_HORIZON_MIN = 1
_HORIZON_MAX = 12

# Metadata limits mirror TimeseriesMetadata in the OpenAPI contract.
_TITLE_MIN = 20
_TITLE_MAX = 511
_DESC_MAX = 2048
_KEYWORDS_MAX = 20
_KEYWORD_LEN_MIN = 1
_KEYWORD_LEN_MAX = 255


def build_forecast_payload(
    series: DemandSeries,
    *,
    title: str,
    description: str,
    keywords: list[str],
    regions: list[int],
    categories: list[int],
    settings: Settings,
) -> dict[str, Any]:
    """Assemble the locked ``POST /api/v1/forecasts`` body (SPEC §9).

    Only the locked fields are emitted: ``pipeline_version``, ``frequency``,
    ``soft_horizon``, ``backtest``, ``recency_factor``, ``timeseries`` (the
    series observations), ``timeseries_metadata`` (title/description and the
    first 20 keywords) and ``filters`` (regions/categories plus the configured
    limit). ``hard_horizon`` and ``strictly_positive`` are intentionally omitted.
    """
    return {
        "pipeline_version": settings.pipeline_version,
        "frequency": settings.frequency,
        "soft_horizon": settings.soft_horizon,
        "backtest": settings.backtest,
        "recency_factor": settings.recency_factor,
        "timeseries": dict(series.observations),
        "timeseries_metadata": {
            "title": title,
            "description": description,
            "keywords": list(keywords[:_KEYWORDS_MAX]),
        },
        "filters": {
            "regions": list(regions),
            "categories": list(categories),
            "limit": settings.filters_limit,
        },
    }


# --------------------------------------------------------------------------- #
# Local validation (no network — there is no /validate endpoint)              #
# --------------------------------------------------------------------------- #


def validate_forecast_data(
    payload: dict[str, Any],
    *,
    min_points: int = 60,
    now: date | None = None,
) -> list[dict[str, str]]:
    """Validate a forecast payload client-side (SPEC §9; no network).

    Returns a list of ``{"field", "message"}`` problems mirroring Sybilion's
    ``ValidationErrorResponse.details``; an empty list means the payload is
    valid. Catching problems here guarantees we never submit (and never spend)
    on a series we already know the API would reject.
    """
    now = now or date.today()
    problems: list[dict[str, str]] = []

    def add(field: str, message: str) -> None:
        problems.append({"field": field, "message": message})

    # --- top-level scalars -------------------------------------------------- #
    if payload.get("pipeline_version") != "v1":
        add("pipeline_version", "pipeline_version must be 'v1'")
    if payload.get("frequency") != "monthly":
        add("frequency", "frequency must be 'monthly'")

    recency = payload.get("recency_factor")
    if not isinstance(recency, (int, float)) or isinstance(recency, bool):
        add("recency_factor", "recency_factor must be a number in [0, 1]")
    elif not (0.0 <= float(recency) <= 1.0):
        add("recency_factor", "recency_factor must be between 0 and 1")

    # --- horizons ----------------------------------------------------------- #
    soft = payload.get("soft_horizon")
    hard = payload.get("hard_horizon")

    def _valid_horizon(value: Any) -> TypeGuard[int]:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and _HORIZON_MIN <= value <= _HORIZON_MAX
        )

    if soft is None and hard is None:
        add("soft_horizon", "at least one of soft_horizon or hard_horizon is required")
    if soft is not None and not _valid_horizon(soft):
        add("soft_horizon", "soft_horizon must be an integer between 1 and 12")
    if hard is not None and not _valid_horizon(hard):
        add("hard_horizon", "hard_horizon must be an integer between 1 and 12")
    if _valid_horizon(soft) and _valid_horizon(hard) and not (hard < soft):
        add("hard_horizon", "hard_horizon must be strictly less than soft_horizon")

    # --- timeseries --------------------------------------------------------- #
    timeseries = payload.get("timeseries")
    if not isinstance(timeseries, dict):
        add("timeseries", "timeseries must be an object of YYYY-MM-01 -> number")
    else:
        problems.extend(
            _validate_timeseries(
                timeseries,
                min_points=min_points,
                now=now,
                strictly_positive=bool(payload.get("strictly_positive")),
            )
        )

    # --- metadata ----------------------------------------------------------- #
    problems.extend(_validate_metadata(payload.get("timeseries_metadata")))

    return problems


def _validate_timeseries(
    timeseries: dict[str, Any],
    *,
    min_points: int,
    now: date,
    strictly_positive: bool,
) -> list[dict[str, str]]:
    """Check the monthly observations dict; helper for :func:`validate_forecast_data`."""
    problems: list[dict[str, str]] = []

    def add(message: str) -> None:
        problems.append({"field": "timeseries", "message": message})

    if len(timeseries) < min_points:
        add(f"timeseries needs >= {min_points} monthly points, got {len(timeseries)}")

    parsed: list[tuple[date, float]] = []
    bad_keys = False
    bad_values = False
    for key, value in timeseries.items():
        try:
            d = parse_month_key(key)
        except (ValueError, TypeError):
            bad_keys = True
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            bad_values = True
            continue
        fval = float(value)
        if not math.isfinite(fval):
            bad_values = True
            continue
        parsed.append((d, fval))

    if bad_keys:
        add("every timeseries key must be a first-of-month date (YYYY-MM-01)")
    if bad_values:
        add("every timeseries value must be a finite number")

    if not parsed:
        return problems

    parsed.sort(key=lambda item: item[0])

    # Chronological, gapless, unique consecutive months.
    for prev, cur in zip(parsed, parsed[1:], strict=False):
        if cur[0] == prev[0]:
            add(f"duplicate month {cur[0].isoformat()}")
            break
        if next_month(prev[0]) != cur[0]:
            add(f"gap or non-consecutive month between {prev[0].isoformat()} and {cur[0].isoformat()}")
            break

    if strictly_positive and any(val < 0 for _, val in parsed):
        add("strictly_positive is set but at least one value is negative")

    # Recency: latest month not in the future and within the trailing 12 months.
    latest = parsed[-1][0]
    this_month_start = date(now.year, now.month, 1)
    if latest > this_month_start:
        add(f"latest month {latest.isoformat()} is in the future")
    else:
        cutoff = this_month_start
        for _ in range(12):
            cutoff = _prev_month(cutoff)
        if latest < cutoff:
            add(
                f"latest month {latest.isoformat()} is older than the trailing 12 months "
                f"(must be >= {cutoff.isoformat()})"
            )

    # Intermittency: Sybilion rejects series with more than ~80% zeros (it needs at
    # least ~20% non-zero observations). Catch it locally so we never spend an API
    # round-trip on a payload the server is guaranteed to 422.
    n_points = len(parsed)
    non_zero = sum(1 for _, val in parsed if abs(val) > 1e-12)
    required_non_zero = math.ceil(0.2 * n_points)
    if n_points > 0 and non_zero < required_non_zero:
        add(
            f"intermittent series: only {non_zero} non-zero of {n_points} points "
            f"(need >= {required_non_zero}; max 80% zeros)"
        )

    return problems


def _validate_metadata(metadata: Any) -> list[dict[str, str]]:
    """Check ``timeseries_metadata``; helper for :func:`validate_forecast_data`."""
    problems: list[dict[str, str]] = []
    if not isinstance(metadata, dict):
        problems.append(
            {"field": "timeseries_metadata", "message": "timeseries_metadata must be an object"}
        )
        return problems

    title = metadata.get("title")
    if not isinstance(title, str) or not (_TITLE_MIN <= len(title) <= _TITLE_MAX):
        problems.append(
            {
                "field": "timeseries_metadata.title",
                "message": f"title must be a string of {_TITLE_MIN}..{_TITLE_MAX} characters",
            }
        )

    description = metadata.get("description")
    if description is not None and (
        not isinstance(description, str) or len(description) > _DESC_MAX
    ):
        problems.append(
            {
                "field": "timeseries_metadata.description",
                "message": f"description must be a string of at most {_DESC_MAX} characters",
            }
        )

    keywords = metadata.get("keywords")
    if keywords is not None:
        if not isinstance(keywords, list):
            problems.append(
                {
                    "field": "timeseries_metadata.keywords",
                    "message": "keywords must be a list of strings",
                }
            )
        else:
            if len(keywords) > _KEYWORDS_MAX:
                problems.append(
                    {
                        "field": "timeseries_metadata.keywords",
                        "message": f"keywords must have at most {_KEYWORDS_MAX} items",
                    }
                )
            for kw in keywords:
                if not isinstance(kw, str) or not (
                    _KEYWORD_LEN_MIN <= len(kw) <= _KEYWORD_LEN_MAX
                ):
                    problems.append(
                        {
                            "field": "timeseries_metadata.keywords",
                            "message": (
                                f"each keyword must be a string of "
                                f"{_KEYWORD_LEN_MIN}..{_KEYWORD_LEN_MAX} characters"
                            ),
                        }
                    )
                    break

    return problems


def _prev_month(d: date) -> date:
    """First day of the month preceding ``d``."""
    year, month = (d.year - 1, 12) if d.month == 1 else (d.year, d.month - 1)
    return date(year, month, 1)


# --------------------------------------------------------------------------- #
# 402 top-up link extraction                                                  #
# --------------------------------------------------------------------------- #


def top_up_url_from_402(response: httpx.Response) -> str | None:
    """Best-effort extraction of a Stripe/checkout top-up URL from a 402 response.

    Looks through the JSON body (common key names and any nested string value
    that looks like a Stripe/checkout URL) and finally the ``Location`` header.
    Returns ``None`` if nothing url-like is found.
    """
    body: Any = None
    try:
        body = response.json()
    except (ValueError, TypeError):
        body = None

    if isinstance(body, dict):
        for key in ("top_up_url", "topup_url", "checkout_url", "payment_url", "url", "stripe_url"):
            value = body.get(key)
            if isinstance(value, str) and _looks_like_topup_url(value):
                return value
        found = _search_dict_for_url(body)
        if found is not None:
            return found

    location = response.headers.get("Location") or response.headers.get("location")
    if isinstance(location, str) and location.strip():
        return location

    return None


def _looks_like_topup_url(value: str) -> bool:
    """Heuristic: an http(s) URL that mentions stripe/checkout/billing/top-up."""
    low = value.lower()
    if not low.startswith(("http://", "https://")):
        return False
    return any(token in low for token in ("stripe", "checkout", "billing", "top", "pay"))


def _search_dict_for_url(obj: Any) -> str | None:
    """Recursively scan a JSON-ish structure for the first top-up-looking URL."""
    if isinstance(obj, dict):
        for value in obj.values():
            found = _search_dict_for_url(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _search_dict_for_url(item)
            if found is not None:
                return found
    elif isinstance(obj, str) and _looks_like_topup_url(obj):
        return obj
    return None


# --------------------------------------------------------------------------- #
# Client                                                                       #
# --------------------------------------------------------------------------- #


class SybilionClient:
    """Async client for the Sybilion forecasting API (SPEC §9).

    Manages its own :class:`httpx.AsyncClient` when none is injected (closed in
    :meth:`__aexit__`); an injected client is used directly and never closed by
    this object.
    """

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = client
        self._owns_client = client is None

    # -- lifecycle ----------------------------------------------------------- #

    def _ensure_client(self) -> httpx.AsyncClient:
        """Return the live client, lazily constructing an owned one if needed."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_client = True
        return self._client

    async def __aenter__(self) -> SybilionClient:
        self._ensure_client()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- request plumbing ---------------------------------------------------- #

    @property
    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _url(self, path: str) -> str:
        return f"{self._base_url}/api/v1/{path.lstrip('/')}"

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        expected: int | None = None,
    ) -> httpx.Response:
        """Send a request and map error status codes to the exception hierarchy.

        ``402`` -> :class:`InsufficientCreditsError` (never retried);
        ``422`` -> :class:`ForecastValidationError`; any other non-2xx (or a 2xx
        that does not match ``expected``) -> :class:`CompassError`.
        """
        client = self._ensure_client()
        response = await client.request(
            method,
            self._url(path),
            headers=self._headers,
            json=json,
        )

        status = response.status_code

        if status == 402:
            top_up = top_up_url_from_402(response)
            raise exceptions.InsufficientCreditsError(
                self._error_message(response, "insufficient credits"),
                top_up_url=top_up,
            )

        if status == 422:
            details = self._validation_details(response)
            raise exceptions.ForecastValidationError(details=details)

        if not (200 <= status < 300):
            raise exceptions.CompassError(
                f"Sybilion {method} {path} failed with HTTP {status}: {self._snippet(response)}"
            )

        if expected is not None and status != expected:
            raise exceptions.CompassError(
                f"Sybilion {method} {path} returned HTTP {status}, expected {expected}: "
                f"{self._snippet(response)}"
            )

        return response

    @staticmethod
    def _snippet(response: httpx.Response, limit: int = 300) -> str:
        text = response.text or ""
        return text[:limit]

    @classmethod
    def _error_message(cls, response: httpx.Response, fallback: str) -> str:
        try:
            body = response.json()
        except (ValueError, TypeError):
            body = None
        if isinstance(body, dict):
            for key in ("error", "message", "detail"):
                value = body.get(key)
                if isinstance(value, str) and value:
                    return value
        snippet = cls._snippet(response)
        return snippet or fallback

    @staticmethod
    def _validation_details(response: httpx.Response) -> list[dict[str, str]]:
        try:
            body = response.json()
        except (ValueError, TypeError):
            body = None
        if isinstance(body, dict):
            details = body.get("details")
            if isinstance(details, list):
                out: list[dict[str, str]] = []
                for item in details:
                    if isinstance(item, dict):
                        out.append(
                            {
                                "field": str(item.get("field", "")),
                                "message": str(item.get("message", "")),
                            }
                        )
                return out
        return [{"field": "", "message": SybilionClient._snippet(response) or "validation failed"}]

    @staticmethod
    def _json_body(response: httpx.Response) -> dict[str, Any]:
        body = response.json()
        if not isinstance(body, dict):
            raise exceptions.CompassError(
                f"expected a JSON object response, got {type(body).__name__}"
            )
        return body

    # -- catalog / account --------------------------------------------------- #

    async def whoami(self) -> dict[str, Any]:
        """Return the authenticated account snapshot (``GET /api/v1/me``)."""
        response = await self._request("GET", "me")
        return self._json_body(response)

    async def list_regions(self) -> list[dict[str, Any]]:
        """List catalog regions (``GET /api/v1/regions`` -> ``items``)."""
        response = await self._request("GET", "regions")
        return self._items(response)

    async def list_categories(self) -> list[dict[str, Any]]:
        """List catalog categories (``GET /api/v1/categories`` -> ``items``)."""
        response = await self._request("GET", "categories")
        return self._items(response)

    @classmethod
    def _items(cls, response: httpx.Response) -> list[dict[str, Any]]:
        body = cls._json_body(response)
        items = body.get("items", [])
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict)]

    # -- forecast lifecycle -------------------------------------------------- #

    async def submit_forecast(self, payload: dict[str, Any]) -> SubmitResult:
        """Submit an async forecast job (``POST /api/v1/forecasts`` -> 202)."""
        response = await self._request("POST", "forecasts", json=payload, expected=202)
        body = self._json_body(response)
        job_id = body.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise exceptions.CompassError(
                f"forecast submit response missing job_id: {self._snippet(response)}"
            )
        poll_url = body.get("poll_url")
        run_id = body.get("run_id")
        return SubmitResult(
            job_id=job_id,
            poll_url=poll_url if isinstance(poll_url, str) else None,
            run_id=run_id if isinstance(run_id, str) else None,
            raw=body,
        )

    async def get_forecast(self, job_id: str) -> JobStatus:
        """Poll a forecast job's status (``GET /api/v1/forecasts/{id}``)."""
        response = await self._request("GET", f"forecasts/{job_id}")
        body = self._json_body(response)
        artifacts_raw = body.get("artifacts", [])
        artifacts = (
            [a for a in artifacts_raw if isinstance(a, dict)]
            if isinstance(artifacts_raw, list)
            else []
        )
        pipeline_error = body.get("pipeline_error")
        return JobStatus(
            job_id=str(body.get("job_id", job_id)),
            status=str(body.get("status", "")),
            artifacts=artifacts,
            pipeline_error=pipeline_error if isinstance(pipeline_error, dict) else None,
            settled=bool(body.get("settled", False)),
            raw=body,
        )

    async def get_forecast_artifact(
        self, job_id: str, name: str = "forecast.json"
    ) -> dict[str, Any]:
        """Download and JSON-decode a forecast artifact for ``job_id``."""
        response = await self._request("GET", f"forecasts/{job_id}/artifacts/{name}")
        try:
            decoded = response.json()
        except (ValueError, TypeError) as exc:
            raise exceptions.CompassError(
                f"artifact {name!r} for job {job_id} was not valid JSON: {self._snippet(response)}"
            ) from exc
        if not isinstance(decoded, dict):
            raise exceptions.CompassError(
                f"artifact {name!r} for job {job_id} was not a JSON object "
                f"(got {type(decoded).__name__})"
            )
        return decoded

    async def poll_until_complete(
        self,
        job_id: str,
        *,
        backoff: Sequence[float],
        timeout: float,
    ) -> JobStatus:
        """Poll ``get_forecast`` until the job settles or ``timeout`` elapses.

        Sleeps through ``backoff`` between polls (the last value repeats once the
        schedule is exhausted). Raises :class:`ForecastJobError` if the job ends
        ``failed``/``canceled`` (carrying ``pipeline_error``) or if ``timeout`` is
        reached before a terminal state.
        """
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        backoff_list = list(backoff) or [1.0]
        index = 0

        while True:
            status = await self.get_forecast(job_id)
            if status.is_terminal:
                if status.status == "completed":
                    return status
                raise exceptions.ForecastJobError(
                    f"forecast job {job_id} ended {status.status}; "
                    f"pipeline_error={status.pipeline_error}"
                )

            now = loop.time()
            if now >= deadline:
                raise exceptions.ForecastJobError(
                    f"forecast job {job_id} did not complete within {timeout:.0f}s "
                    f"(last status={status.status!r})"
                )

            delay = backoff_list[min(index, len(backoff_list) - 1)]
            index += 1
            remaining = deadline - now
            await asyncio.sleep(min(delay, remaining))


__all__ = [
    "JobStatus",
    "SubmitResult",
    "SybilionClient",
    "build_forecast_payload",
    "top_up_url_from_402",
    "validate_forecast_data",
]
