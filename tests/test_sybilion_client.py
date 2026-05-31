"""Tests for :class:`SybilionClient` (SPEC §9) — network mocked with respx.

Covers the forecast lifecycle (submit -> poll -> artifact), status transitions,
error mapping (402/422/4xx/5xx), the 402 top-up-link extraction, and
``poll_until_complete`` with ``asyncio.sleep`` monkeypatched to a no-op.
"""

from __future__ import annotations

import asyncio
import json as jsonlib

import httpx
import pytest
import respx

from demand_compass import exceptions
from demand_compass.clients.sybilion import (
    JobStatus,
    SubmitResult,
    SybilionClient,
    top_up_url_from_402,
)

BASE_URL = "https://api.sybilion.test"
API_KEY = "sk-test-123"


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def client() -> SybilionClient:
    """A client with an injected httpx.AsyncClient so respx can intercept it."""
    httpx_client = httpx.AsyncClient()
    return SybilionClient(api_key=API_KEY, base_url=BASE_URL, client=httpx_client)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make asyncio.sleep a no-op so polling tests run instantly."""

    async def _instant(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _instant)


# --------------------------------------------------------------------------- #
# JobStatus model behaviour                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "status,terminal",
    [
        ("queued", False),
        ("running", False),
        ("completed", True),
        ("failed", True),
        ("canceled", True),
    ],
)
def test_jobstatus_is_terminal(status: str, terminal: bool):
    js = JobStatus(job_id="j", status=status)
    assert js.is_terminal is terminal


def test_jobstatus_artifact_names():
    js = JobStatus(
        job_id="j",
        status="completed",
        artifacts=[{"name": "forecast.json"}, {"name": ""}, {"nope": 1}, {"name": "chart.png"}],
    )
    assert js.artifact_names == ["forecast.json", "chart.png"]


# --------------------------------------------------------------------------- #
# whoami / catalog                                                            #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_whoami_sends_bearer_and_returns_body(client: SybilionClient):
    route = respx.get(f"{BASE_URL}/api/v1/me").mock(
        return_value=httpx.Response(200, json={"user_id": "u1", "tier": "pro"})
    )
    async with client:
        body = await client.whoami()
    assert body == {"user_id": "u1", "tier": "pro"}
    assert route.calls.last.request.headers["Authorization"] == f"Bearer {API_KEY}"


@respx.mock
async def test_list_regions_extracts_items(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/regions").mock(
        return_value=httpx.Response(
            200, json={"items": [{"code": 276, "name": "Germany"}, "garbage"]}
        )
    )
    async with client:
        regions = await client.list_regions()
    assert regions == [{"code": 276, "name": "Germany"}]


@respx.mock
async def test_list_categories_extracts_items(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/categories").mock(
        return_value=httpx.Response(200, json={"items": [{"id": 9, "name": "Health"}]})
    )
    async with client:
        cats = await client.list_categories()
    assert cats == [{"id": 9, "name": "Health"}]


# --------------------------------------------------------------------------- #
# submit_forecast (202)                                                       #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_submit_forecast_202_returns_submit_result(client: SybilionClient):
    route = respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(
            202,
            json={"job_id": "job-abc", "poll_url": "/api/v1/forecasts/job-abc", "run_id": "r1"},
        )
    )
    async with client:
        result = await client.submit_forecast({"pipeline_version": "v1"})
    assert isinstance(result, SubmitResult)
    assert result.job_id == "job-abc"
    assert result.poll_url == "/api/v1/forecasts/job-abc"
    assert result.run_id == "r1"
    assert result.raw["job_id"] == "job-abc"
    # The body we passed was forwarded as JSON.
    assert jsonlib.loads(route.calls.last.request.content) == {"pipeline_version": "v1"}


@respx.mock
async def test_submit_forecast_non_202_is_compass_error(client: SybilionClient):
    # A 200 (not the expected 202) should be rejected.
    respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(200, json={"job_id": "x"})
    )
    async with client:
        with pytest.raises(exceptions.CompassError):
            await client.submit_forecast({})


@respx.mock
async def test_submit_forecast_missing_job_id_raises(client: SybilionClient):
    respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(202, json={"poll_url": "/x"})
    )
    async with client:
        with pytest.raises(exceptions.CompassError):
            await client.submit_forecast({})


# --------------------------------------------------------------------------- #
# get_forecast status snapshot                                                #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_get_forecast_parses_status(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/job-1").mock(
        return_value=httpx.Response(
            200,
            json={
                "job_id": "job-1",
                "status": "completed",
                "artifacts": [{"name": "forecast.json"}],
                "settled": True,
            },
        )
    )
    async with client:
        status = await client.get_forecast("job-1")
    assert isinstance(status, JobStatus)
    assert status.status == "completed"
    assert status.is_terminal
    assert status.artifact_names == ["forecast.json"]
    assert status.settled is True


@respx.mock
async def test_get_forecast_carries_pipeline_error(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/job-2").mock(
        return_value=httpx.Response(
            200,
            json={
                "job_id": "job-2",
                "status": "failed",
                "pipeline_error": {"code": "E1", "message": "boom"},
            },
        )
    )
    async with client:
        status = await client.get_forecast("job-2")
    assert status.status == "failed"
    assert status.pipeline_error == {"code": "E1", "message": "boom"}


# --------------------------------------------------------------------------- #
# get_forecast_artifact                                                       #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_get_forecast_artifact_returns_json(client: SybilionClient):
    artifact = {"point": {"2025-05-01": 0.7}, "quantiles": {"p50": {"2025-05-01": 0.7}}}
    respx.get(f"{BASE_URL}/api/v1/forecasts/job-3/artifacts/forecast.json").mock(
        return_value=httpx.Response(200, json=artifact)
    )
    async with client:
        out = await client.get_forecast_artifact("job-3")
    assert out == artifact


@respx.mock
async def test_get_forecast_artifact_custom_name(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/job-3/artifacts/other.json").mock(
        return_value=httpx.Response(200, json={"k": 1})
    )
    async with client:
        out = await client.get_forecast_artifact("job-3", name="other.json")
    assert out == {"k": 1}


@respx.mock
async def test_get_forecast_artifact_invalid_json_raises(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/job-4/artifacts/forecast.json").mock(
        return_value=httpx.Response(200, content=b"not json", headers={"content-type": "text/plain"})
    )
    async with client:
        with pytest.raises(exceptions.CompassError):
            await client.get_forecast_artifact("job-4")


@respx.mock
async def test_get_forecast_artifact_non_object_raises(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/job-5/artifacts/forecast.json").mock(
        return_value=httpx.Response(200, json=[1, 2, 3])
    )
    async with client:
        with pytest.raises(exceptions.CompassError):
            await client.get_forecast_artifact("job-5")


# --------------------------------------------------------------------------- #
# poll_until_complete                                                         #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_poll_until_complete_reaches_completed(client: SybilionClient):
    # queued -> running -> completed across three polls.
    responses = [
        httpx.Response(200, json={"job_id": "p1", "status": "queued"}),
        httpx.Response(200, json={"job_id": "p1", "status": "running"}),
        httpx.Response(
            200,
            json={
                "job_id": "p1",
                "status": "completed",
                "artifacts": [{"name": "forecast.json"}],
            },
        ),
    ]
    route = respx.get(f"{BASE_URL}/api/v1/forecasts/p1").mock(side_effect=responses)
    async with client:
        final = await client.poll_until_complete("p1", backoff=[0.01], timeout=100.0)
    assert final.status == "completed"
    assert final.is_terminal
    assert route.call_count == 3


@respx.mock
async def test_poll_completed_first_poll(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/p2").mock(
        return_value=httpx.Response(200, json={"job_id": "p2", "status": "completed"})
    )
    async with client:
        final = await client.poll_until_complete("p2", backoff=[5.0], timeout=100.0)
    assert final.status == "completed"


@respx.mock
async def test_poll_failed_raises_forecast_job_error(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/p3").mock(
        return_value=httpx.Response(
            200,
            json={"job_id": "p3", "status": "failed", "pipeline_error": {"message": "nan"}},
        )
    )
    async with client:
        with pytest.raises(exceptions.ForecastJobError) as exc:
            await client.poll_until_complete("p3", backoff=[0.01], timeout=100.0)
    # pipeline_error detail surfaces in the message.
    assert "nan" in str(exc.value) or "pipeline_error" in str(exc.value)


@respx.mock
async def test_poll_canceled_raises_forecast_job_error(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/p4").mock(
        return_value=httpx.Response(200, json={"job_id": "p4", "status": "canceled"})
    )
    async with client:
        with pytest.raises(exceptions.ForecastJobError):
            await client.poll_until_complete("p4", backoff=[0.01], timeout=100.0)


async def test_poll_timeout_raises(client: SybilionClient, monkeypatch: pytest.MonkeyPatch):
    # Drive a fake monotonic clock so the deadline is exceeded after one poll
    # without any real waiting.
    ticks = iter([0.0, 0.0, 1000.0, 2000.0, 3000.0])

    class FakeLoop:
        def time(self) -> float:
            return next(ticks)

    monkeypatch.setattr(asyncio, "get_event_loop", lambda: FakeLoop())

    with respx.mock(base_url=BASE_URL) as mock:
        mock.get("/api/v1/forecasts/p5").mock(
            return_value=httpx.Response(200, json={"job_id": "p5", "status": "running"})
        )
        async with client:
            with pytest.raises(exceptions.ForecastJobError) as exc:
                await client.poll_until_complete("p5", backoff=[0.01], timeout=10.0)
    assert "p5" in str(exc.value)


# --------------------------------------------------------------------------- #
# Error mapping: 402 / 422 / other                                            #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_402_raises_insufficient_credits_with_top_up_url(client: SybilionClient):
    respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(
            402,
            json={
                "error": "insufficient credits",
                "top_up_url": "https://checkout.stripe.com/pay/cs_test_123",
            },
        )
    )
    async with client:
        with pytest.raises(exceptions.InsufficientCreditsError) as exc:
            await client.submit_forecast({})
    assert exc.value.top_up_url == "https://checkout.stripe.com/pay/cs_test_123"


@respx.mock
async def test_402_top_up_url_from_location_header(client: SybilionClient):
    respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(
            402,
            json={"error": "insufficient credits"},
            headers={"Location": "https://billing.example.com/topup"},
        )
    )
    async with client:
        with pytest.raises(exceptions.InsufficientCreditsError) as exc:
            await client.submit_forecast({})
    assert exc.value.top_up_url == "https://billing.example.com/topup"


@respx.mock
async def test_422_raises_validation_error_with_details(client: SybilionClient):
    respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(
            422,
            json={
                "details": [
                    {"field": "timeseries", "message": "too short"},
                    {"field": "soft_horizon", "message": "bad"},
                ]
            },
        )
    )
    async with client:
        with pytest.raises(exceptions.ForecastValidationError) as exc:
            await client.submit_forecast({})
    assert exc.value.details == [
        {"field": "timeseries", "message": "too short"},
        {"field": "soft_horizon", "message": "bad"},
    ]


@respx.mock
async def test_500_raises_compass_error_with_status(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/me").mock(
        return_value=httpx.Response(500, text="internal boom")
    )
    async with client:
        with pytest.raises(exceptions.CompassError) as exc:
            await client.whoami()
    assert "500" in str(exc.value)
    assert "internal boom" in str(exc.value)


@respx.mock
async def test_404_raises_compass_error(client: SybilionClient):
    respx.get(f"{BASE_URL}/api/v1/forecasts/missing").mock(
        return_value=httpx.Response(404, text="not found")
    )
    async with client:
        with pytest.raises(exceptions.CompassError):
            await client.get_forecast("missing")


@respx.mock
async def test_402_never_retried_single_call(client: SybilionClient):
    route = respx.post(f"{BASE_URL}/api/v1/forecasts").mock(
        return_value=httpx.Response(402, json={"error": "no credits"})
    )
    async with client:
        with pytest.raises(exceptions.InsufficientCreditsError):
            await client.submit_forecast({})
    # The 402 path must not retry — exactly one request was made.
    assert route.call_count == 1


# --------------------------------------------------------------------------- #
# top_up_url_from_402 helper                                                  #
# --------------------------------------------------------------------------- #


def test_top_up_url_from_known_key():
    resp = httpx.Response(
        402, json={"top_up_url": "https://checkout.stripe.com/abc"}
    )
    assert top_up_url_from_402(resp) == "https://checkout.stripe.com/abc"


def test_top_up_url_nested_scan():
    resp = httpx.Response(
        402, json={"meta": {"links": {"pay": "https://billing.example.com/pay/123"}}}
    )
    assert top_up_url_from_402(resp) == "https://billing.example.com/pay/123"


def test_top_up_url_from_location_header_only():
    resp = httpx.Response(402, text="", headers={"Location": "https://x.example.com/topup"})
    assert top_up_url_from_402(resp) == "https://x.example.com/topup"


def test_top_up_url_none_when_absent():
    resp = httpx.Response(402, json={"error": "nope"})
    assert top_up_url_from_402(resp) is None


# --------------------------------------------------------------------------- #
# Lifecycle: client ownership                                                 #
# --------------------------------------------------------------------------- #


@respx.mock
async def test_injected_client_not_closed_on_exit():
    httpx_client = httpx.AsyncClient()
    sc = SybilionClient(api_key=API_KEY, base_url=BASE_URL, client=httpx_client)
    respx.get(f"{BASE_URL}/api/v1/me").mock(return_value=httpx.Response(200, json={"ok": 1}))
    async with sc:
        await sc.whoami()
    # An injected client is used directly and must NOT be closed by SybilionClient.
    assert not httpx_client.is_closed
    await httpx_client.aclose()


@respx.mock
async def test_owned_client_is_closed_on_exit():
    sc = SybilionClient(api_key=API_KEY, base_url=BASE_URL)
    respx.get(f"{BASE_URL}/api/v1/me").mock(return_value=httpx.Response(200, json={"ok": 1}))
    async with sc:
        await sc.whoami()
        owned = sc._client  # noqa: SLF001 — inspect the internally created client
    assert owned is not None
    assert owned.is_closed


@respx.mock
async def test_no_auth_header_when_api_key_none():
    sc = SybilionClient(api_key=None, base_url=BASE_URL, client=httpx.AsyncClient())
    route = respx.get(f"{BASE_URL}/api/v1/me").mock(
        return_value=httpx.Response(200, json={"ok": 1})
    )
    async with sc:
        await sc.whoami()
    assert "Authorization" not in route.calls.last.request.headers


@respx.mock
async def test_base_url_trailing_slash_normalized():
    sc = SybilionClient(api_key=API_KEY, base_url=BASE_URL + "/", client=httpx.AsyncClient())
    route = respx.get(f"{BASE_URL}/api/v1/me").mock(
        return_value=httpx.Response(200, json={"ok": 1})
    )
    async with sc:
        await sc.whoami()
    assert route.called
