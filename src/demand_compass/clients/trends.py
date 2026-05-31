"""Google Trends client via the Apify actor (SPEC §6/§8.3).

Pulls monthly Google-Trends interest (relative 0..100) for keyword baskets,
one ISO country at a time, full history (``timeframe="2004-present"``) so every
series clears the >= 60-point floor with margin. Raw per-keyword monthly dicts
are cached because Apify is metered and rate-limited.

Apify run endpoint::

    POST {apify_base_url}/v2/acts/{actor_path}/run-sync-get-dataset-items?token=<token>

where ``actor_path`` is the actor id with ``/`` replaced by ``~`` (e.g.
``apify/google-trends-scraper`` -> ``apify~google-trends-scraper``). The request
body is the actor input JSON (:func:`build_actor_input`) and the response is a
JSON array of dataset items.

ACTOR I/O (verified against the live ``apify/google-trends-scraper``): the input
schema fields are ``searchTerms`` (list), ``geo``, ``timeRange`` (``"all"`` gives
full-history MONTHLY points), ``isMultiple``, ``maxItems`` (see
:func:`build_actor_input`). Each dataset item carries a flat
``interestOverTime_timelineData`` list whose points look like
``{"time": "<epoch secs>", "formattedTime": "Jan 2004", "value": [<int>],
"hasData": [bool]}``. :func:`parse_actor_items` reads ``value[0]`` and the epoch
``time``, bucketing to the first of each month. It stays defensive (also handling
nested ``interestOverTime.timelineData`` and flat per-date rows, and several date
encodings) so a schema change only touches :func:`build_actor_input` /
:func:`parse_actor_items`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import httpx

from demand_compass import exceptions
from demand_compass.contracts import month_key

if TYPE_CHECKING:
    from demand_compass.cache import DiskCache

#: Module logger. Per the observability convention, libraries must NOT configure
#: logging at import time; the CLI attaches a handler via
#: :func:`demand_compass.observability.configure_logging`. Failures here are
#: emitted at WARNING so they surface even without that handler.
log = logging.getLogger(__name__)

# Loosely-tried date formats for string timestamps (after epoch handling).
_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",  # 2015-01-01
    "%Y/%m/%d",  # 2015/01/01
    "%Y-%m-%dT%H:%M:%S",  # ISO with time
    "%Y-%m-%d %H:%M:%S",
    "%b %Y",  # Jan 2015
    "%B %Y",  # January 2015
    "%b %d, %Y",  # Jan 1, 2015
    "%B %d, %Y",  # January 1, 2015
    "%d %b %Y",  # 1 Jan 2015
    "%d %B %Y",  # 1 January 2015
    "%Y-%m",  # 2015-01
)

# Per-row keys that may hold the date.
_DATE_KEYS: tuple[str, ...] = ("date", "time", "formattedTime", "formattedAxisTime")
# Per-row keys that may hold the interest value (besides the keyword itself).
_VALUE_KEYS: tuple[str, ...] = ("value", "interest", "values", "extracted_value")


#: Aliases mapped onto the actor's ``timeRange`` enum. "all" is the only value that
#: yields full-history MONTHLY points; the spec's "2004-present" language maps to it.
_TIMERANGE_ALIASES: dict[str, str] = {
    "2004-present": "all",
    "2004 - present": "all",
    "2004-now": "all",
    "all-time": "all",
    "alltime": "all",
}


def build_actor_input(keyword: str, geo: str, timeframe: str) -> dict[str, Any]:
    """Build the Apify ``apify/google-trends-scraper`` actor input for one keyword.

    Fields match the actor's published input schema (verified against the live
    actor): a single-term ``searchTerms`` request for one ``geo``, full-history
    monthly data via ``timeRange="all"``. ``timeframe`` aliases such as
    "2004-present" are mapped onto the actor's enum.

    Args:
        keyword: The search term to pull.
        geo: Google Trends geo code (ISO alpha-2, e.g. ``"DE"``; ``""`` = worldwide).
        timeframe: Google Trends time range; ``"all"`` (default) for monthly history.
            Common aliases are normalized; any other value is passed through.

    Returns:
        The actor input JSON body.
    """
    time_range = _TIMERANGE_ALIASES.get(timeframe.strip().lower(), timeframe)
    return {
        "searchTerms": [keyword],
        "geo": geo,
        "timeRange": time_range,
        "isMultiple": False,
        "maxItems": 0,
    }


def _coerce_date(raw: Any) -> date | None:
    """Best-effort parse of a loosely-typed timestamp into a calendar date.

    Handles epoch seconds (int/float or numeric string) and the string formats
    in :data:`_DATE_FORMATS`. Returns ``None`` when nothing parses.
    """
    if raw is None:
        return None

    # Epoch seconds as a number.
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            return datetime.utcfromtimestamp(float(raw)).date()
        except (OverflowError, OSError, ValueError):
            return None

    if not isinstance(raw, str):
        return None

    text = raw.strip()
    if not text:
        return None

    # Numeric string -> epoch seconds.
    if text.lstrip("+-").isdigit():
        try:
            return datetime.utcfromtimestamp(int(text)).date()
        except (OverflowError, OSError, ValueError):
            return None

    # Drop a trailing "Z" (UTC marker) that strptime cannot consume.
    candidate = text[:-1] if text.endswith("Z") else text
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(candidate, fmt).date()
        except ValueError:
            continue
    return None


def _coerce_value(raw: Any) -> float | None:
    """Best-effort parse of a loosely-typed interest value into a float.

    Accepts numbers, numeric strings, and single-element lists (Google Trends
    ``timelineData`` rows carry ``value: [v]``). Returns ``None`` when nothing
    finite can be extracted.
    """
    if isinstance(raw, bool):  # bools are ints in Python; reject explicitly.
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val == val and val not in (float("inf"), float("-inf")) else None
    if isinstance(raw, str):
        try:
            val = float(raw.strip())
        except ValueError:
            return None
        return val if val == val and val not in (float("inf"), float("-inf")) else None
    if isinstance(raw, (list, tuple)):
        for item in raw:
            got = _coerce_value(item)
            if got is not None:
                return got
    return None


def _value_from_row(row: dict[str, Any], keyword: str) -> float | None:
    """Pull the interest value out of a flat per-date row.

    Prefers a column named after the keyword, then the generic value keys.
    """
    if keyword in row:
        got = _coerce_value(row[keyword])
        if got is not None:
            return got
    lowered = {str(k).lower(): v for k, v in row.items()}
    kw_lower = keyword.lower()
    if kw_lower in lowered:
        got = _coerce_value(lowered[kw_lower])
        if got is not None:
            return got
    for key in _VALUE_KEYS:
        if key in row:
            got = _coerce_value(row[key])
            if got is not None:
                return got
    return None


def _date_from_row(row: dict[str, Any]) -> date | None:
    """Pull and parse the date out of a flat per-date row."""
    for key in _DATE_KEYS:
        if key in row:
            parsed = _coerce_date(row[key])
            if parsed is not None:
                return parsed
    return None


def _collect_pairs(items: Any, keyword: str, pairs: list[tuple[date, float]]) -> None:
    """Recursively harvest (date, value) pairs from defensively-typed actor output.

    Handles flat per-date rows, the nested
    ``interestOverTime.timelineData`` shape, and arbitrary lists/dicts wrapping
    either. Mutates ``pairs`` in place.
    """
    if isinstance(items, list):
        for item in items:
            _collect_pairs(item, keyword, pairs)
        return

    if not isinstance(items, dict):
        return

    # Nested {"interestOverTime": {"timelineData": [...]}} (or timelineData direct).
    interest = items.get("interestOverTime")
    if isinstance(interest, dict) and "timelineData" in interest:
        _collect_pairs(interest["timelineData"], keyword, pairs)
        return
    if "timelineData" in items:
        _collect_pairs(items["timelineData"], keyword, pairs)
        return

    # Flattened timelineData key — the real actor emits "interestOverTime_timelineData".
    # Recurse into any list-valued key whose name contains "timelinedata".
    for key, value in items.items():
        if isinstance(value, list) and "timelinedata" in str(key).lower():
            _collect_pairs(value, keyword, pairs)
            return

    # Flat per-date row: a date plus a value.
    row_date = _date_from_row(items)
    if row_date is not None:
        row_value = _value_from_row(items, keyword)
        if row_value is not None:
            pairs.append((row_date, row_value))


def parse_actor_items(items: list[dict[str, Any]], keyword: str) -> dict[str, float]:
    """Parse Apify actor dataset items into a monthly interest series.

    Defensive against the unverified actor schema (see module docstring): handles
    flat per-date rows and the nested ``interestOverTime.timelineData`` shape,
    parses dates loosely (epoch seconds, ``YYYY-MM-DD``, ``Mon YYYY``, ...), and
    buckets every value to the first-of-month. When several values fall in the
    same month they are averaged.

    Args:
        items: The JSON array of dataset items returned by the actor run.
        keyword: The search term the items were pulled for (used to find the
            keyword-named value column in flat rows).

    Returns:
        ``{"YYYY-MM-01": value}`` (Google Trends 0..100 interest). Empty dict if
        nothing parseable is found.
    """
    pairs: list[tuple[date, float]] = []
    _collect_pairs(items, keyword, pairs)

    buckets: dict[str, list[float]] = {}
    for d, value in pairs:
        key = month_key(d)
        buckets.setdefault(key, []).append(value)

    result: dict[str, float] = {}
    for key in sorted(buckets):
        vals = buckets[key]
        result[key] = sum(vals) / len(vals)
    return result


class TrendsClient:
    """Async Google Trends client backed by the Apify actor (SPEC §6/§8.3).

    Network I/O uses :class:`httpx.AsyncClient`. Following the project's
    dependency-injection pattern, an injected ``client`` is used directly and
    never closed by this object; if ``client`` is ``None`` an internal one is
    created and owned (closed on ``__aexit__``).
    """

    def __init__(
        self,
        *,
        token: str | None,
        actor: str,
        base_url: str,
        cache: DiskCache | None = None,
        timeframe: str = "all",
        client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
        max_concurrency: int = 1,
        actor_memory_mb: int | None = None,
    ) -> None:
        """Initialise the client.

        Args:
            token: Apify API token (sent as the ``token`` query param). May be
                ``None`` until a request is actually made.
            actor: Apify actor id, e.g. ``"apify/google-trends-scraper"``.
            base_url: Apify API base, e.g. ``"https://api.apify.com"``.
            cache: Optional :class:`~demand_compass.cache.DiskCache` for raw pulls.
            timeframe: Google Trends time range applied to every pull.
            client: Optional externally-owned ``httpx.AsyncClient``. If supplied
                it is used directly and never closed here.
            timeout: Request timeout (seconds) for an internally-created client.
        """
        self.token = token
        self.actor = actor
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.timeframe = timeframe
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None
        self.actor_memory_mb = actor_memory_mb
        # Bounds concurrent Apify actor runs (a basket fans out across many keywords).
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    @property
    def actor_path(self) -> str:
        """The actor id with ``/`` replaced by ``~`` for the run URL."""
        return self.actor.replace("/", "~")

    @property
    def run_url(self) -> str:
        """Full ``run-sync-get-dataset-items`` endpoint for the configured actor."""
        return f"{self.base_url}/v2/acts/{self.actor_path}/run-sync-get-dataset-items"

    async def __aenter__(self) -> TrendsClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
            self._owns_client = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        """Return an ``httpx.AsyncClient`` and whether the caller must close it."""
        if self._client is not None:
            return self._client, False
        return httpx.AsyncClient(timeout=self.timeout), True

    async def _run_actor(self, keyword: str, geo: str) -> list[dict[str, Any]]:
        """POST the actor input and return the JSON dataset items array.

        Raises:
            exceptions.TrendsError: On any HTTP/transport/decoding failure.
        """
        body = build_actor_input(keyword, geo, self.timeframe)
        params: dict[str, Any] = {}
        if self.token:
            params["token"] = self.token
        if self.actor_memory_mb:
            # Lower per-run memory so more runs fit the account's total-memory cap.
            params["memory"] = self.actor_memory_mb
        client, must_close = self._get_client()
        try:
            async with self._semaphore:  # cap concurrent Apify runs
                response = await client.post(self.run_url, json=body, params=params)
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            snippet = exc.response.text[:200]
            raise exceptions.TrendsError(
                f"Apify actor {self.actor!r} returned HTTP {exc.response.status_code} "
                f"for keyword {keyword!r} (geo={geo!r}): {snippet}"
            ) from exc
        except httpx.HTTPError as exc:
            raise exceptions.TrendsError(
                f"Apify request failed for keyword {keyword!r} (geo={geo!r}): {exc}"
            ) from exc
        except ValueError as exc:  # JSON decode error
            raise exceptions.TrendsError(
                f"Apify returned non-JSON body for keyword {keyword!r} (geo={geo!r}): {exc}"
            ) from exc
        finally:
            if must_close:
                with contextlib.suppress(Exception):
                    await client.aclose()

        if isinstance(payload, list):
            return payload
        # Tolerate a wrapped {"items": [...]} envelope just in case.
        if isinstance(payload, dict):
            items = payload.get("items")
            if isinstance(items, list):
                return items
            return [payload]
        return []

    async def fetch_keyword(self, keyword: str, geo: str) -> dict[str, float]:
        """Fetch one keyword's monthly Google Trends interest for a country.

        Returns the cached series when present (keyed by
        :func:`~demand_compass.cache.trends_cache_key`); otherwise runs the actor,
        parses the result, caches it, and returns it.

        Args:
            keyword: The search term.
            geo: Google Trends geo (ISO alpha-2).

        Returns:
            ``{"YYYY-MM-01": value}`` with Google Trends 0..100 interest values.

        Raises:
            exceptions.TrendsError: On HTTP/transport/decoding failure.
        """
        # Lazy import: the cache module is a sibling that may not exist during
        # isolated self-checks; only required when a cache is actually wired in.
        cache_key: str | None = None
        if self.cache is not None:
            from demand_compass.cache import trends_cache_key

            cache_key = trends_cache_key(keyword, geo, self.timeframe)
            cached = self.cache.get_json("trends", cache_key)
            if isinstance(cached, dict):
                return {str(k): float(v) for k, v in cached.items()}

        items = await self._run_actor(keyword, geo)
        series = parse_actor_items(items, keyword)

        if self.cache is not None and cache_key is not None:
            self.cache.set_json("trends", cache_key, series)
        return series

    async def fetch_basket(
        self, keywords: list[str], geo: str
    ) -> dict[str, dict[str, float]]:
        """Fetch a basket of keywords for one country in a SINGLE actor run.

        Keywords are de-duplicated (case-insensitively). All keywords are sent
        to Apify in one request, which is much more memory-efficient than
        running one actor per keyword.
        """
        unique: list[str] = []
        seen: set[str] = set()
        for kw in keywords:
            cleaned = kw.strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            unique.append(cleaned)

        if not unique:
            return {}

        # 1. Prepare input for multiple keywords
        time_range = _TIMERANGE_ALIASES.get(self.timeframe.strip().lower(), self.timeframe)
        body = {
            "searchTerms": unique,
            "geo": geo,
            "timeRange": time_range,
            "isMultiple": True, # Crucial: tells the actor to handle the list
            "maxItems": 0,
        }

        # 2. Run the actor once
        log.info("trends: fetching basket of %d keywords for geo=%s", len(unique), geo)
        params: dict[str, Any] = {}
        if self.token:
            params["token"] = self.token
        if self.actor_memory_mb:
            params["memory"] = self.actor_memory_mb
        
        client, must_close = self._get_client()
        try:
            async with self._semaphore:
                response = await client.post(self.run_url, json=body, params=params)
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:
            log.warning("trends: basket fetch failed for geo=%s: %s (type: %s)", geo, exc, type(exc).__name__)
            return {}
        finally:
            if must_close:
                await client.aclose()

        # 3. Parse results for each keyword
        items = payload if isinstance(payload, list) else payload.get("items", [payload])
        
        basket: dict[str, dict[str, float]] = {}
        for kw in unique:
            # parse_actor_items handles extracting the specific keyword from the shared results
            series = parse_actor_items(items, kw)
            basket[kw] = series
            
        return basket
