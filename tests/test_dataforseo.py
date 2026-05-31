"""Tests for the DataForSEO demand client (clients/dataforseo.py).

Network is always mocked with respx against the confirmed
``/v3/dataforseo_labs/google/historical_search_volume/live`` shape:
``tasks[0].result[0].items[].keyword_info.monthly_searches[]`` of
``{year, month, search_volume}``. No real API is called.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
from pathlib import Path

import httpx
import pytest
import respx

from demand_compass.catalog import dataforseo_location_code
from demand_compass.clients.dataforseo import (
    DataForSEOClient,
    parse_historical_search_volume,
)
from demand_compass.exceptions import DataForSEOError

BASE = "https://api.dataforseo.com"
RUN_URL = f"{BASE}/v3/dataforseo_labs/google/historical_search_volume/live"


def _monthly(n: int, *, start_year: int = 2019, base: int = 100) -> list[dict]:
    """n consecutive monthly entries {year, month, search_volume} from start_year-01."""
    out: list[dict] = []
    y, m = start_year, 1
    for i in range(n):
        out.append({"year": y, "month": m, "search_volume": base + i})
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _response(keywords_to_months: dict[str, int]) -> dict:
    """Build a historical_search_volume response with the real nesting."""
    items = [
        {"keyword": kw, "keyword_info": {"monthly_searches": _monthly(n)}}
        for kw, n in keywords_to_months.items()
    ]
    return {
        "status_code": 20000,
        "status_message": "Ok.",
        "tasks": [{"status_code": 20000, "result": [{"items": items}]}],
    }


# --------------------------------------------------------------------------- #
# parse_historical_search_volume                                              #
# --------------------------------------------------------------------------- #


def test_parse_reads_keyword_info_monthly_searches() -> None:
    payload = _response({"meditation app": 72, "habit tracker": 60})
    out = parse_historical_search_volume(payload)
    assert set(out) == {"meditation app", "habit tracker"}
    assert len(out["meditation app"]) == 72
    assert out["meditation app"]["2019-01-01"] == 100.0
    # keys are first-of-month, chronological-parseable
    assert "2024-12-01" in out["meditation app"]


def test_parse_falls_back_to_top_level_monthly_searches() -> None:
    payload = {
        "tasks": [{"status_code": 20000, "result": [{"items": [
            {"keyword": "k", "monthly_searches": _monthly(60)},
        ]}]}]
    }
    out = parse_historical_search_volume(payload)
    assert len(out["k"]) == 60


def test_parse_real_fixture_from_live_probe() -> None:
    """Parse the REAL response captured from a live probe (US, schema 0.1.x).

    Locks the confirmed nesting tasks[].result[].items[].keyword_info.monthly_searches[].
    """
    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "dataforseo_real.json").read_text()
    )
    out = parse_historical_search_volume(payload)
    assert set(out) == {"habit tracker", "meditation app", "sleep tracker"}
    # the captured first month is 2018-10 with an absolute integer volume
    assert out["habit tracker"]["2018-10-01"] == 14800.0
    # all values are absolute (>> 100, i.e. not a 0-100 index) and finite
    assert max(out["meditation app"].values()) > 100
    assert all(v == v and v >= 0 for v in out["sleep tracker"].values())


def test_parse_skips_items_without_keyword_or_data() -> None:
    payload = {"tasks": [{"result": [{"items": [
        {"keyword_info": {"monthly_searches": _monthly(60)}},  # no keyword
        {"keyword": "x", "keyword_info": {}},  # no monthly data
        {"keyword": "y", "keyword_info": {"monthly_searches": _monthly(60)}},
    ]}]}]}
    out = parse_historical_search_volume(payload)
    assert set(out) == {"y"}


# --------------------------------------------------------------------------- #
# fetch_basket (respx)                                                         #
# --------------------------------------------------------------------------- #


def test_location_code_mapping() -> None:
    # DataForSEO country codes are 2000 + ISO-numeric.
    assert dataforseo_location_code("DE") == 2276
    assert dataforseo_location_code("US") == 2840
    assert dataforseo_location_code("GB") == 2826


@respx.mock
async def test_fetch_basket_one_request_for_whole_basket_with_auth() -> None:
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=_response({"a one": 72, "b two": 72}))
    )
    async with httpx.AsyncClient() as raw:
        client = DataForSEOClient(login="user@x.com", password="pw", client=raw)
        out = await client.fetch_basket(["a one", "b two"], "DE")

    assert set(out) == {"a one", "b two"}
    assert len(out["a one"]) == 72
    # exactly ONE request for the whole basket (not per-keyword)
    assert route.call_count == 1
    req = route.calls.last.request
    body = __import__("json").loads(req.content)
    assert body[0]["keywords"] == ["a one", "b two"]
    assert body[0]["location_code"] == 2276  # DE
    assert body[0]["language_code"] == "de"
    # HTTP Basic auth header present and correct
    expected = "Basic " + base64.b64encode(b"user@x.com:pw").decode()
    assert req.headers.get("authorization") == expected


@respx.mock
async def test_fetch_basket_uses_prebaked_base64_header() -> None:
    """A pre-encoded Base64 token is sent verbatim as Authorization: Basic <...>."""
    token = base64.b64encode(b"user@x.com:pw").decode()
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=_response({"k": 60}))
    )
    async with httpx.AsyncClient() as raw:
        # login/password omitted; only the Base64 token is provided.
        client = DataForSEOClient(login=None, password=None, auth_b64=token, client=raw)
        await client.fetch_basket(["k"], "DE")
    assert route.calls.last.request.headers.get("authorization") == f"Basic {token}"


@respx.mock
async def test_fetch_basket_dedupes_and_caps(tmp_path) -> None:
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=_response({"x": 60}))
    )
    async with httpx.AsyncClient() as raw:
        client = DataForSEOClient(login="u", password="p", client=raw)
        await client.fetch_basket(["X", "x", " x ", "Y"], "US")
    body = __import__("json").loads(route.calls.last.request.content)
    # case-insensitive dedupe keeps first spelling; both distinct terms kept.
    assert body[0]["keywords"] == ["X", "Y"]
    assert body[0]["location_code"] == 2840  # US


@respx.mock
async def test_fetch_basket_caches_second_call(tmp_path) -> None:
    from demand_compass.cache import DiskCache

    cache = DiskCache(tmp_path / "cache")
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=_response({"k": 60}))
    )
    async with httpx.AsyncClient() as raw:
        c = DataForSEOClient(login="u", password="p", client=raw, cache=cache)
        await c.fetch_basket(["k"], "DE")
        await c.fetch_basket(["k"], "DE")
    assert route.call_count == 1  # second call served from cache


@respx.mock
async def test_http_error_raises_dataforseo_error() -> None:
    respx.post(RUN_URL).mock(return_value=httpx.Response(401, text="auth failed"))
    async with httpx.AsyncClient() as raw:
        client = DataForSEOClient(login="u", password="p", client=raw)
        with pytest.raises(DataForSEOError):
            await client.fetch_basket(["k"], "DE")


@respx.mock
async def test_task_status_error_raises_dataforseo_error() -> None:
    bad = {"status_code": 20000, "tasks": [{"status_code": 40501, "status_message": "bad"}]}
    respx.post(RUN_URL).mock(return_value=httpx.Response(200, json=bad))
    async with httpx.AsyncClient() as raw:
        client = DataForSEOClient(login="u", password="p", client=raw)
        with pytest.raises(DataForSEOError):
            await client.fetch_basket(["k"], "DE")


async def test_empty_keyword_list_returns_empty() -> None:
    client = DataForSEOClient(login="u", password="p")
    assert await client.fetch_basket([], "DE") == {}


# --------------------------------------------------------------------------- #
# Failure surfacing: a failing request is logged at WARNING (no secrets)       #
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def capture_warnings(caplog: pytest.LogCaptureFixture, logger_name: str):
    """Capture records from ``logger_name`` even when ``propagate`` is disabled.

    ``configure_logging`` sets ``propagate=False`` on the ``demand_compass`` logger
    (a process-global side effect that can leak in from sibling tests). caplog's
    handler lives on the root logger and relies on propagation, so we attach it to
    the target logger directly — making capture robust to test-ordering.
    """
    logger = logging.getLogger(logger_name)
    logger.addHandler(caplog.handler)
    prev_level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with caplog.at_level(logging.WARNING, logger=logger_name):
            yield
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(prev_level)


@respx.mock
async def test_fetch_basket_warns_on_http_error_with_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failing request (HTTP 402) logs a WARNING with the status before raising.

    Mirrors the TrendsClient behaviour: the real reason reaches WARNING so the
    failure is diagnosable without -v. The error still propagates unchanged.
    """
    respx.post(RUN_URL).mock(return_value=httpx.Response(402, text="payment required"))

    with capture_warnings(caplog, "demand_compass.clients.dataforseo"):
        async with httpx.AsyncClient() as raw:
            client = DataForSEOClient(login="u", password="p", client=raw)
            with pytest.raises(DataForSEOError):
                await client.fetch_basket(["k"], "DE")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "expected a WARNING when the DataForSEO request fails"
    msg = warnings[0].getMessage()
    assert "402" in msg  # the HTTP status is surfaced
    # neither the login/password nor a Base64 auth token is ever logged
    assert "Basic" not in msg


@respx.mock
async def test_fetch_basket_warns_when_request_succeeds_but_basket_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A 200 response with no usable monthly volume logs an empty-basket WARNING.

    This is the opaque failure mode: the request succeeded, so no exception is
    raised, yet every series is empty. The WARNING makes that visible.
    """
    empty = {"status_code": 20000, "tasks": [{"status_code": 20000, "result": [{"items": []}]}]}
    respx.post(RUN_URL).mock(return_value=httpx.Response(200, json=empty))

    with capture_warnings(caplog, "demand_compass.clients.dataforseo"):
        async with httpx.AsyncClient() as raw:
            client = DataForSEOClient(login="u", password="p", client=raw)
            basket = await client.fetch_basket(["k"], "DE")

    assert basket == {}
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("empty basket" in r.getMessage() for r in warnings)
    auth_token = base64.b64encode(b"u:p").decode()
    assert all(auth_token not in r.getMessage() for r in warnings)
