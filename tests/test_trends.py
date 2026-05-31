"""Tests for the Google Trends / Apify client (SPEC §6/§8.3, clients/trends.py).

Network is always mocked with respx. The Apify ``run-sync-get-dataset-items``
endpoint returns a JSON array of dataset items; we assert the actor ``/`` -> ``~``
path translation and the ``token`` query param, exercise the defensive
:func:`parse_actor_items` against two item shapes, verify ``fetch_keyword``
caching (no second HTTP call), and ``fetch_basket`` dedupe + skip-on-error.
"""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path

import httpx
import pytest
import respx

from demand_compass.cache import DiskCache, trends_cache_key
from demand_compass.clients.trends import (
    TrendsClient,
    build_actor_input,
    parse_actor_items,
)
from demand_compass.exceptions import TrendsError

# --------------------------------------------------------------------------- #
# Shared constants / fixtures                                                 #
# --------------------------------------------------------------------------- #

BASE_URL = "https://api.apify.com"
ACTOR = "apify/google-trends-scraper"
ACTOR_PATH = "apify~google-trends-scraper"
TOKEN = "test-token-123"
TIMEFRAME = "all"  # actor enum value for full-history MONTHLY output

# The exact URL the client should POST to (without query string).
RUN_URL = f"{BASE_URL}/v2/acts/{ACTOR_PATH}/run-sync-get-dataset-items"


@pytest.fixture
def disk_cache(tmp_path) -> DiskCache:
    """A DiskCache rooted in the test's tmp_path."""
    return DiskCache(tmp_path / "cache")


def make_client(
    *,
    client: httpx.AsyncClient,
    cache: DiskCache | None = None,
    token: str | None = TOKEN,
) -> TrendsClient:
    """Build a TrendsClient with an injected httpx client (never closed by it)."""
    return TrendsClient(
        token=token,
        actor=ACTOR,
        base_url=BASE_URL,
        cache=cache,
        timeframe=TIMEFRAME,
        client=client,
    )


# --------------------------------------------------------------------------- #
# build_actor_input + URL/path properties                                     #
# --------------------------------------------------------------------------- #


def test_build_actor_input_shape() -> None:
    body = build_actor_input("yoga app", "DE", TIMEFRAME)
    # Fields match the verified actor input schema (no isPublic/outputMode).
    assert body["searchTerms"] == ["yoga app"]
    assert body["geo"] == "DE"
    assert body["timeRange"] == "all"
    assert body["isMultiple"] is False
    assert body["maxItems"] == 0
    assert "isPublic" not in body
    assert "outputMode" not in body


def test_build_actor_input_maps_timeframe_aliases_to_all() -> None:
    # The spec's "2004-present" language maps onto the actor enum value "all".
    assert build_actor_input("k", "US", "2004-present")["timeRange"] == "all"
    assert build_actor_input("k", "US", "2004 - present")["timeRange"] == "all"
    # An explicit valid enum passes through unchanged.
    assert build_actor_input("k", "US", "today 5-y")["timeRange"] == "today 5-y"


def test_actor_path_replaces_slash_with_tilde() -> None:
    c = TrendsClient(token=TOKEN, actor=ACTOR, base_url=BASE_URL)
    assert c.actor_path == ACTOR_PATH
    assert "/" not in c.actor_path
    assert c.run_url == RUN_URL


def test_base_url_trailing_slash_stripped() -> None:
    c = TrendsClient(token=TOKEN, actor=ACTOR, base_url=BASE_URL + "/")
    assert c.run_url == RUN_URL


# --------------------------------------------------------------------------- #
# parse_actor_items — shape 1: flat per-date rows                             #
# --------------------------------------------------------------------------- #


def test_parse_flat_rows_keyword_named_column() -> None:
    """Flat rows with a column named after the keyword bucket to first-of-month."""
    items = [
        {"date": "2015-01-15", "yoga": 40},
        {"date": "2015-02-03", "yoga": 60},
        {"date": "2015-03-20", "yoga": 80},
    ]
    out = parse_actor_items(items, "yoga")
    assert out == {"2015-01-01": 40.0, "2015-02-01": 60.0, "2015-03-01": 80.0}
    # every key is first-of-month
    assert all(k.endswith("-01") for k in out)


def test_parse_flat_rows_generic_value_key_and_monthly_average() -> None:
    """Generic 'value' key; two rows in the same month are averaged."""
    items = [
        {"date": "2020-06-01", "value": 10},
        {"date": "2020-06-28", "value": 30},  # same month -> averaged with the above
        {"date": "2020-07-10", "value": 50},
    ]
    out = parse_actor_items(items, "anything")
    assert out["2020-06-01"] == 20.0  # mean of 10 and 30
    assert out["2020-07-01"] == 50.0


def test_parse_flat_rows_formatted_time_and_interest_key() -> None:
    items = [
        {"formattedTime": "Jan 2018", "interest": 25},
        {"formattedTime": "Feb 2018", "interest": 75},
    ]
    out = parse_actor_items(items, "kw")
    assert out == {"2018-01-01": 25.0, "2018-02-01": 75.0}


# --------------------------------------------------------------------------- #
# parse_actor_items — shape 2: nested interestOverTime.timelineData (epochs)  #
# --------------------------------------------------------------------------- #


def test_parse_nested_timeline_data_with_epoch_times() -> None:
    """Nested interestOverTime.timelineData rows carry epoch-second 'time' + value:[v]."""
    # epoch seconds for first-of-month UTC dates
    # 2015-01-01 = 1420070400, 2015-02-01 = 1422748800, 2015-03-01 = 1425168000
    items = [
        {
            "interestOverTime": {
                "timelineData": [
                    {"time": "1420070400", "value": [11]},
                    {"time": "1422748800", "value": [22]},
                    {"time": "1425168000", "value": [33]},
                ]
            }
        }
    ]
    out = parse_actor_items(items, "kw")
    assert out == {"2015-01-01": 11.0, "2015-02-01": 22.0, "2015-03-01": 33.0}


def test_parse_nested_timeline_data_numeric_epoch_and_formatted_axis() -> None:
    """Epoch as an int, and a row using formattedAxisTime instead of time."""
    items = [
        {
            "interestOverTime": {
                "timelineData": [
                    {"time": 1420070400, "value": [5]},  # 2015-01-01
                    {"formattedAxisTime": "Feb 2015", "value": [9]},
                ]
            }
        }
    ]
    out = parse_actor_items(items, "kw")
    assert out == {"2015-01-01": 5.0, "2015-02-01": 9.0}


def test_parse_returns_empty_when_nothing_parseable() -> None:
    assert parse_actor_items([{"unrelated": "junk"}], "kw") == {}
    assert parse_actor_items([], "kw") == {}


def test_parse_real_actor_shape_from_fixture() -> None:
    """The REAL actor item shape (flat ``interestOverTime_timelineData``) parses.

    Captured from a live ``apify/google-trends-scraper`` run: each item carries a
    flat ``interestOverTime_timelineData`` list of points with an epoch ``time`` and
    a one-element ``value`` list.
    """
    items = json.loads(
        (Path(__file__).parent / "fixtures" / "apify_trends_item.json").read_text()
    )
    out = parse_actor_items(items, "ai journal")
    # 6 monthly points in the fixture (2 zero + 4 non-zero), keyed first-of-month.
    assert len(out) == 6
    assert out["2004-01-01"] == 0.0  # value:[0], hasData:[false]
    assert out["2019-04-01"] == 1.0  # value:[1] read from the one-element list
    assert all(v == v and v >= 0 for v in out.values())  # finite, non-negative


# --------------------------------------------------------------------------- #
# fetch_keyword — happy path, URL/path/token assertions                       #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_fetch_keyword_hits_correct_url_and_token() -> None:
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(
            200,
            json=[
                {"date": "2021-01-10", "value": 10},
                {"date": "2021-02-10", "value": 20},
            ],
        )
    )
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        out = await client.fetch_keyword("running", "GB")

    assert out == {"2021-01-01": 10.0, "2021-02-01": 20.0}
    assert route.called
    request = route.calls.last.request
    # token query param carried correctly
    assert request.url.params.get("token") == TOKEN
    # actor path used the ~ form, not /
    assert ACTOR_PATH in str(request.url)
    assert "apify/google-trends-scraper" not in str(request.url)
    # body is the actor input
    import json as _json

    body = _json.loads(request.content)
    assert body["searchTerms"] == ["running"]
    assert body["geo"] == "GB"


@respx.mock
async def test_fetch_keyword_no_token_omits_param() -> None:
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=[{"date": "2021-01-10", "value": 10}])
    )
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw, token=None)
        await client.fetch_keyword("kw", "DE")
    assert "token" not in route.calls.last.request.url.params


@respx.mock
async def test_fetch_keyword_sends_memory_param_when_configured() -> None:
    """A configured per-run memory is sent as the ``memory`` query param.

    The free-tier account caps total actor memory; requesting 1024MB/run (vs the
    actor's 4096MB default) lets several runs fit. Omitted when not configured.
    """
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=[{"date": "2021-01-10", "value": 10}])
    )
    async with httpx.AsyncClient() as raw:
        client = TrendsClient(
            token=TOKEN, actor=ACTOR, base_url=BASE_URL, client=raw, actor_memory_mb=1024
        )
        await client.fetch_keyword("kw", "US")
    assert route.calls.last.request.url.params.get("memory") == "1024"

    # Default (None) omits the param.
    route2 = respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, json=[{"date": "2021-01-10", "value": 10}])
    )
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)  # no actor_memory_mb
        await client.fetch_keyword("kw2", "US")
    assert "memory" not in route2.calls.last.request.url.params


@respx.mock
async def test_fetch_keyword_parses_wrapped_items_envelope() -> None:
    """A {"items": [...]} envelope is tolerated, not just a bare array."""
    respx.post(RUN_URL).mock(
        return_value=httpx.Response(
            200, json={"items": [{"date": "2022-05-04", "value": 42}]}
        )
    )
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        out = await client.fetch_keyword("kw", "US")
    assert out == {"2022-05-01": 42.0}


# --------------------------------------------------------------------------- #
# fetch_keyword — caching (second call must NOT hit HTTP)                      #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_fetch_keyword_caches_and_skips_second_http(disk_cache: DiskCache) -> None:
    route = respx.post(RUN_URL).mock(
        return_value=httpx.Response(
            200,
            json=[
                {"date": "2019-01-10", "value": 7},
                {"date": "2019-02-10", "value": 8},
            ],
        )
    )
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw, cache=disk_cache)
        first = await client.fetch_keyword("Meditation", "DE")
        # exactly one HTTP call so far
        assert route.call_count == 1

        second = await client.fetch_keyword("Meditation", "DE")
        # NO second HTTP call — served from cache
        assert route.call_count == 1

    assert first == second == {"2019-01-01": 7.0, "2019-02-01": 8.0}

    # the cache really holds the parsed monthly dict under the trends namespace
    key = trends_cache_key("Meditation", "DE", TIMEFRAME)
    cached = disk_cache.get_json("trends", key)
    assert cached == {"2019-01-01": 7.0, "2019-02-01": 8.0}


@respx.mock
async def test_fetch_keyword_reads_preexisting_cache_without_http(
    disk_cache: DiskCache,
) -> None:
    """A warm cache entry is served directly; the endpoint is never touched."""
    key = trends_cache_key("preheated", "DE", TIMEFRAME)
    disk_cache.set_json("trends", key, {"2010-01-01": 99.0})

    route = respx.post(RUN_URL).mock(return_value=httpx.Response(200, json=[]))
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw, cache=disk_cache)
        out = await client.fetch_keyword("preheated", "DE")

    assert out == {"2010-01-01": 99.0}
    assert not route.called


# --------------------------------------------------------------------------- #
# fetch_basket — dedupe + skip-on-error                                       #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_fetch_basket_dedupes_keywords() -> None:
    """Case-insensitive duplicates collapse to a single HTTP call per keyword."""

    def _responder(request: httpx.Request) -> httpx.Response:
        import json as _json

        term = _json.loads(request.content)["searchTerms"][0]
        # value derived from the term so we can tell series apart
        val = 11 if term.lower() == "yoga" else 22
        return httpx.Response(200, json=[{"date": "2020-01-05", "value": val}])

    route = respx.post(RUN_URL).mock(side_effect=_responder)

    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        basket = await client.fetch_basket(["Yoga", "yoga", "  YOGA ", "Pilates"], "DE")

    # only two unique keywords -> two HTTP calls
    assert route.call_count == 2
    # first spelling of the deduped keyword is kept
    assert set(basket.keys()) == {"Yoga", "Pilates"}
    assert basket["Yoga"] == {"2020-01-01": 11.0}
    assert basket["Pilates"] == {"2020-01-01": 22.0}


@respx.mock
async def test_fetch_basket_skips_keyword_that_errors() -> None:
    """A keyword whose request fails (HTTP 500) is skipped; others survive."""

    def _responder(request: httpx.Request) -> httpx.Response:
        import json as _json

        term = _json.loads(request.content)["searchTerms"][0]
        if term == "boom":
            return httpx.Response(500, text="actor crashed")
        return httpx.Response(200, json=[{"date": "2020-01-05", "value": 50}])

    respx.post(RUN_URL).mock(side_effect=_responder)

    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        basket = await client.fetch_basket(["good", "boom", "alsoGood"], "DE")

    # the erroring keyword is dropped; the good ones are present
    assert "boom" not in basket
    assert basket["good"] == {"2020-01-01": 50.0}
    assert basket["alsoGood"] == {"2020-01-01": 50.0}


# --------------------------------------------------------------------------- #
# fetch_basket — failure surfacing: a failing keyword is named at WARNING      #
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
async def test_fetch_basket_warns_naming_failing_keyword_on_500(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A keyword whose pull raises (HTTP 500) logs a WARNING naming that keyword.

    This is the default (no -v) failure-surfacing path: the opaque empty-basket
    run becomes diagnosable because the failing keyword + reason reach WARNING.
    """

    def _responder(request: httpx.Request) -> httpx.Response:
        import json as _json

        term = _json.loads(request.content)["searchTerms"][0]
        if term == "boom":
            return httpx.Response(500, text="actor crashed")
        return httpx.Response(200, json=[{"date": "2020-01-05", "value": 50}])

    respx.post(RUN_URL).mock(side_effect=_responder)

    with capture_warnings(caplog, "demand_compass.clients.trends"):
        async with httpx.AsyncClient() as raw:
            client = make_client(client=raw)
            await client.fetch_basket(["good", "boom"], "DE")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    # the failing keyword is named in a WARNING record
    named = [r for r in warnings if "boom" in r.getMessage()]
    assert named, f"expected a WARNING naming 'boom', got: {[r.getMessage() for r in warnings]}"
    msg = named[0].getMessage()
    assert "500" in msg  # the HTTP status is surfaced
    # the Apify token is NEVER logged
    assert TOKEN not in msg


@respx.mock
async def test_fetch_basket_warns_naming_failing_keyword_on_402(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An Apify 402 (actor-memory/credit limit) on a keyword is named at WARNING.

    402 is the real-world opaque failure on the free tier; the WARNING must name
    the keyword and the status so the user is not left guessing.
    """
    respx.post(RUN_URL).mock(
        return_value=httpx.Response(402, text="actor memory limit exceeded")
    )

    with capture_warnings(caplog, "demand_compass.clients.trends"):
        async with httpx.AsyncClient() as raw:
            client = make_client(client=raw)
            basket = await client.fetch_basket(["meditation"], "DE")

    assert basket == {}  # every keyword failed -> empty basket
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    named = [r for r in warnings if "meditation" in r.getMessage()]
    assert named, "expected a WARNING naming the failing keyword 'meditation'"
    assert "402" in named[0].getMessage()
    assert TOKEN not in named[0].getMessage()


@respx.mock
async def test_fetch_basket_empty_keyword_list() -> None:
    route = respx.post(RUN_URL).mock(return_value=httpx.Response(200, json=[]))
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        basket = await client.fetch_basket(["   ", ""], "DE")
    assert basket == {}
    assert not route.called


# --------------------------------------------------------------------------- #
# Error mapping — HTTP failure -> TrendsError                                 #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_http_error_raises_trends_error() -> None:
    respx.post(RUN_URL).mock(return_value=httpx.Response(503, text="upstream down"))
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        with pytest.raises(TrendsError) as ei:
            await client.fetch_keyword("kw", "DE")
    assert "503" in str(ei.value)


@respx.mock
async def test_transport_error_raises_trends_error() -> None:
    respx.post(RUN_URL).mock(side_effect=httpx.ConnectError("no route"))
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        with pytest.raises(TrendsError):
            await client.fetch_keyword("kw", "DE")


@respx.mock
async def test_non_json_body_raises_trends_error() -> None:
    respx.post(RUN_URL).mock(
        return_value=httpx.Response(200, text="not json at all <<<")
    )
    async with httpx.AsyncClient() as raw:
        client = make_client(client=raw)
        with pytest.raises(TrendsError):
            await client.fetch_keyword("kw", "DE")


# --------------------------------------------------------------------------- #
# Context manager — owns/does-not-own injected client                         #
# --------------------------------------------------------------------------- #


async def test_injected_client_not_closed_on_aexit() -> None:
    async with httpx.AsyncClient() as raw:
        async with make_client(client=raw) as client:
            assert client._client is raw
        # injected client must remain open after the TrendsClient context exits
        assert not raw.is_closed


async def test_internal_client_created_and_closed() -> None:
    client = TrendsClient(token=TOKEN, actor=ACTOR, base_url=BASE_URL)
    async with client:
        assert client._client is not None
        internal = client._client
    assert internal.is_closed
    assert client._client is None
