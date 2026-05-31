"""DataForSEO demand client (SPEC §6 alternative source).

The DataForSEO Labs ``historical_search_volume`` endpoint returns **absolute**
monthly Google search volume per keyword, with a true per-country breakdown for
all Demand Compass markets — the recommended per-country primary (vs the relative,
slow, free-tier-flaky Apify Google Trends actor).

API (verified against the docs):

    POST {base_url}/v3/dataforseo_labs/google/historical_search_volume/live
    body: [{"keywords": [<=700], "location_code": <int>, "language_code": "<str>"}]
    auth: HTTP Basic (login / password)
    monthly history at: tasks[0].result[0].items[].keyword_info.monthly_searches[]
      each: {"year": int, "month": int, "search_volume": int}

The whole keyword basket is fetched in ONE request (unlike Trends' per-keyword
pulls). Values are absolute counts, so :func:`series.normalize_basket` must use its
``minmax`` scale (not the 0-100 ``/100`` path).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import httpx

from demand_compass import catalog
from demand_compass.contracts import month_key
from demand_compass.exceptions import DataForSEOError

if TYPE_CHECKING:
    from demand_compass.cache import DiskCache

_ENDPOINT = "/v3/dataforseo_labs/google/historical_search_volume/live"
_MAX_KEYWORDS = 700  # documented per-task cap

#: Module logger. Per the observability convention, libraries must NOT configure
#: logging at import time; the CLI attaches a handler via
#: :func:`demand_compass.observability.configure_logging`. Request failures are
#: emitted at WARNING so they surface even without that handler. No secret values
#: (login/password/Base64 auth token) are ever logged.
log = logging.getLogger(__name__)


class DataForSEOClient:
    """Async DataForSEO Labs client; basket-compatible with ``TrendsClient``."""

    def __init__(
        self,
        *,
        login: str | None,
        password: str | None,
        auth_b64: str | None = None,
        base_url: str = "https://api.dataforseo.com",
        cache: DiskCache | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Initialise the client.

        Args:
            login: DataForSEO API login (HTTP Basic username).
            password: DataForSEO API password (HTTP Basic password).
            auth_b64: Pre-encoded ``base64("login:password")`` for the
                ``Authorization: Basic <...>`` header (as shown in the DataForSEO
                dashboard). Takes precedence over ``login``/``password`` when set.
            base_url: API base, e.g. ``"https://api.dataforseo.com"``.
            cache: Optional :class:`~demand_compass.cache.DiskCache` for raw baskets.
            client: Optional externally-owned ``httpx.AsyncClient`` (used directly,
                never closed here); when ``None`` one is created and owned.
            timeout: Request timeout (seconds) for an internally-created client.
        """
        self.login = login
        self.password = password
        self.auth_b64 = auth_b64
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> DataForSEOClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
            self._owns_client = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def run_url(self) -> str:
        """Full historical-search-volume endpoint URL."""
        return f"{self.base_url}{_ENDPOINT}"

    def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._client is not None:
            return self._client, False
        return httpx.AsyncClient(timeout=self.timeout), True

    async def fetch_basket(
        self, keywords: list[str], geo: str
    ) -> dict[str, dict[str, float]]:
        """Fetch a whole keyword basket's monthly search volume for one country.

        De-duplicates keywords (case-insensitively), maps ``geo`` to a DataForSEO
        ``location_code`` + ``language_code``, and issues ONE request for the basket.
        Returns the cached basket when present (keyed by geo + language + keywords).

        Args:
            keywords: The seed keyword basket (capped at 700).
            geo: ISO α2 market code (e.g. ``"DE"``).

        Returns:
            ``{keyword: {"YYYY-MM-01": search_volume}}`` for the keywords the API
            returned data for (absolute monthly volume).

        Raises:
            DataForSEOError: On HTTP failure or a non-OK task status.
        """
        unique: list[str] = []
        seen: set[str] = set()
        for kw in keywords:
            cleaned = kw.strip()
            low = cleaned.lower()
            if cleaned and low not in seen:
                seen.add(low)
                unique.append(cleaned)
        if not unique:
            return {}
        unique = unique[:_MAX_KEYWORDS]

        location_code = catalog.dataforseo_location_code(geo)
        language_code = catalog.LANGUAGE_BY_MARKET.get(geo.upper(), "en")

        cache_key: str | None = None
        if self.cache is not None:
            from demand_compass.cache import DiskCache as _DC

            cache_key = _DC.make_key(
                "dataforseo", location_code, language_code, *sorted(low for low in seen)
            )
            cached = self.cache.get_json("dataforseo", cache_key)
            if isinstance(cached, dict):
                return {
                    str(kw): {str(m): float(v) for m, v in ser.items()}
                    for kw, ser in cached.items()
                }

        body = [
            {
                "keywords": unique,
                "location_code": location_code,
                "language_code": language_code,
            }
        ]
        payload = await self._post(body, geo)
        basket = parse_historical_search_volume(payload)

        # A successful request that yields no usable data is the opaque failure
        # mode this observability work targets: surface it at WARNING so an empty
        # basket is diagnosable without -v (request succeeded; the API simply
        # returned no monthly volume for these keywords/location).
        if not basket or all(not series for series in basket.values()):
            log.warning(
                "dataforseo: empty basket for geo=%s (location_code=%s, "
                "language_code=%s) — request succeeded but no monthly volume "
                "returned for %d keyword(s)",
                geo,
                location_code,
                language_code,
                len(unique),
            )

        if self.cache is not None and cache_key is not None:
            self.cache.set_json("dataforseo", cache_key, basket)
        return basket

    async def _post(self, body: list[dict[str, Any]], geo: str) -> dict[str, Any]:
        client, must_close = self._get_client()
        # A pre-encoded Base64 token is sent as the Authorization header directly;
        # otherwise httpx builds Basic auth from (login, password).
        headers: dict[str, str] | None = None
        auth: Any = httpx.USE_CLIENT_DEFAULT
        if self.auth_b64:
            headers = {"Authorization": f"Basic {self.auth_b64.strip()}"}
        elif self.login is not None and self.password is not None:
            auth = (self.login, self.password)
        # Each failure is logged at WARNING before re-raising (behaviour unchanged:
        # the caller still receives the DataForSEOError) so the real reason — the
        # HTTP status/message — is visible without -v. %r/%s never emit the
        # login/password or Base64 auth token.
        try:
            response = await client.post(self.run_url, json=body, auth=auth, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            err = DataForSEOError(
                f"DataForSEO returned HTTP {exc.response.status_code} for geo={geo!r}: "
                f"{exc.response.text[:200]}"
            )
            log.warning("dataforseo: request for geo=%s failed: %s", geo, err)
            raise err from exc
        except httpx.HTTPError as exc:
            err = DataForSEOError(f"DataForSEO request failed for geo={geo!r}: {exc}")
            log.warning("dataforseo: request for geo=%s failed: %s", geo, err)
            raise err from exc
        except ValueError as exc:
            err = DataForSEOError(f"DataForSEO returned non-JSON for geo={geo!r}: {exc}")
            log.warning("dataforseo: request for geo=%s failed: %s", geo, err)
            raise err from exc
        finally:
            if must_close:
                await client.aclose()

        # Top-level + task status: 20000 == ok.
        status = data.get("status_code")
        if status is not None and int(status) >= 40000:
            err = DataForSEOError(f"DataForSEO error {status}: {data.get('status_message')}")
            log.warning("dataforseo: request for geo=%s failed: %s", geo, err)
            raise err
        tasks = data.get("tasks") or []
        for task in tasks:
            tstatus = task.get("status_code")
            if tstatus is not None and int(tstatus) >= 40000:
                err = DataForSEOError(
                    f"DataForSEO task error {tstatus}: {task.get('status_message')}"
                )
                log.warning("dataforseo: request for geo=%s failed: %s", geo, err)
                raise err
        return data


def parse_historical_search_volume(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Parse a historical_search_volume response into per-keyword monthly series.

    Walks ``tasks[].result[].items[]`` and, for each item, reads the keyword and its
    ``keyword_info.monthly_searches`` (falling back to a top-level ``monthly_searches``)
    into ``{"YYYY-MM-01": search_volume}``. Items without a keyword or any monthly
    data are skipped.

    Args:
        payload: The decoded JSON response body.

    Returns:
        ``{keyword: {"YYYY-MM-01": float}}`` (absolute monthly search volume).
    """
    out: dict[str, dict[str, float]] = {}
    for task in payload.get("tasks") or []:
        for result in task.get("result") or []:
            for item in result.get("items") or []:
                if not isinstance(item, dict):
                    continue
                keyword = item.get("keyword")
                if not keyword:
                    continue
                info = item.get("keyword_info")
                monthly = (
                    info.get("monthly_searches")
                    if isinstance(info, dict)
                    else item.get("monthly_searches")
                )
                series = _parse_monthly(monthly)
                if series:
                    out[str(keyword)] = series
    return out


def _parse_monthly(monthly: Any) -> dict[str, float]:
    """Coerce a ``monthly_searches`` list into a ``{YYYY-MM-01: float}`` series."""
    if not isinstance(monthly, list):
        return {}
    series: dict[str, float] = {}
    for entry in monthly:
        if not isinstance(entry, dict):
            continue
        year = entry.get("year")
        month = entry.get("month")
        volume = entry.get("search_volume")
        if year is None or month is None or volume is None:
            continue
        try:
            from datetime import date as _date

            key = month_key(_date(int(year), int(month), 1))
            series[key] = float(volume)
        except (TypeError, ValueError):
            continue
    return series
