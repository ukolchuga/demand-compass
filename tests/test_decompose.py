"""Tests for the decompose stage (SPEC §8.1).

Covers both decompose providers, with no network or subprocess ever touched:

* ``anthropic`` — a fake ``anthropic.AsyncAnthropic`` whose ``messages.create``
  returns an object with ``.content`` blocks (a ``tool_use`` block carrying the
  decomposition dict).
* ``openai_oauth`` — a fake :class:`CodexClient` whose ``complete_structured``
  returns the decomposition dict (no ``codex`` subprocess is spawned).
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from demand_compass.cache import DiskCache, decompose_cache_key
from demand_compass.config import Settings
from demand_compass.contracts import CompassState, IdeaDecomposition
from demand_compass.exceptions import CodexError, DecomposeError
from demand_compass.nodes.decompose import (
    DECOMPOSITION_TOOL_NAME,
    decompose,
)

# --------------------------------------------------------------------------- #
# Fakes                                                                       #
# --------------------------------------------------------------------------- #


class _Block:
    """A stand-in for an Anthropic content block (tool_use or text)."""

    def __init__(self, *, type: str, name: str | None = None, input: Any = None) -> None:
        self.type = type
        self.name = name
        self.input = input


class _Response:
    """A stand-in for the Messages API response object."""

    def __init__(self, content: list[Any]) -> None:
        self.content = content


class _FakeMessages:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class FakeAnthropic:
    """Minimal fake of ``anthropic.AsyncAnthropic`` with a ``messages.create``."""

    def __init__(self, response: Any) -> None:
        self.messages = _FakeMessages(response)
        self.closed = False

    async def close(self) -> None:  # pragma: no cover - injected clients aren't closed
        self.closed = True

    @property
    def call_count(self) -> int:
        return len(self.messages.calls)


class FakeBedrock:
    """Minimal fake of ``anthropic.AsyncAnthropicBedrock``.

    Bedrock returns the same ``tool_use`` content-block shape as the direct
    Anthropic Messages API, so this mirrors :class:`FakeAnthropic` exactly (a
    ``messages.create`` coroutine that records its kwargs and returns/raises the
    canned response). No boto3, AWS, or network is ever touched.
    """

    def __init__(self, response: Any) -> None:
        self.messages = _FakeMessages(response)
        self.closed = False

    async def close(self) -> None:  # pragma: no cover - injected clients aren't closed
        self.closed = True

    @property
    def call_count(self) -> int:
        return len(self.messages.calls)


class FakeCodex:
    """Minimal fake of ``CodexClient`` — returns a payload (or raises) directly."""

    def __init__(self, payload: Any) -> None:
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    async def complete_structured(
        self, prompt: str, *, schema: dict[str, Any], model: str | None = None
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema": schema, "model": model})
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    @property
    def call_count(self) -> int:
        return len(self.calls)


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #


def _valid_payload() -> dict[str, Any]:
    """A valid decomposition tool-input dict.

    Each ``weight`` is individually within the contract's [0,1] range, but the two
    sum to 1.2 (not 1.0) so ``IdeaDecomposition`` must normalize them to 0.5 each.
    """
    return {
        "primitives": [
            {
                "id": "ai_journaling",
                "label": "AI journaling",
                "weight": 0.6,  # un-normalized on purpose (0.6 + 0.6 = 1.2)
                "seed_keywords": ["ai journal", "journaling app", "mood diary"],
                "driver_keywords": ["mental health", "self-reflection", "journaling habit"],
                # codes out of order + a dupe + an out-of-range code to exercise
                # validate_driver_categories (range, dedupe, sort).
                "sybilion_driver_categories": [10, 9, 10, 99],
            },
            {
                "id": "wellness",
                "label": "Wellness tracking",
                "weight": 0.6,
                "seed_keywords": ["wellness app", "habit tracker", "meditation"],
                "driver_keywords": ["consumer wellness", "health spending"],
                "sybilion_driver_categories": [9],
            },
        ]
    }


def _tool_response(payload: dict[str, Any]) -> _Response:
    return _Response(
        [
            _Block(type="text", input=None),  # a stray text block should be ignored
            _Block(type="tool_use", name=DECOMPOSITION_TOOL_NAME, input=payload),
        ]
    )


@pytest.fixture
def settings() -> Settings:
    # Anthropic-provider settings; the injected fake client is used directly.
    return Settings(decompose_provider="anthropic", anthropic_api_key="unused-test-key")


@pytest.fixture
def openai_settings() -> Settings:
    # openai_oauth-provider settings; the injected FakeCodex is used directly.
    return Settings(decompose_provider="openai_oauth")


@pytest.fixture
def bedrock_settings() -> Settings:
    # bedrock-provider settings; the injected FakeBedrock is used directly.
    # _env_file=None so the developer's real .env can never leak into the test.
    return Settings(_env_file=None, decompose_provider="bedrock")


@pytest.fixture
def state() -> CompassState:
    return CompassState(raw_text="An AI journaling app with wellness tracking")


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #


async def test_decompose_returns_valid_decomposition_with_normalized_weights(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(_tool_response(_valid_payload()))

    result = await decompose(state, settings=settings, client=client)

    assert set(result) == {"idea_id", "decomposition"}
    decomp = result["decomposition"]
    assert isinstance(decomp, IdeaDecomposition)

    # idea_id derived from raw_text (state had none set).
    assert result["idea_id"] == decomp.idea_id
    assert decomp.idea_id.startswith("idea_")
    assert decomp.raw_text == state.raw_text

    # Weights normalized to sum ~1 (started as 2.0 / 2.0).
    total = sum(p.weight for p in decomp.primitives)
    assert math.isclose(total, 1.0, abs_tol=1e-9)
    assert all(math.isclose(p.weight, 0.5, abs_tol=1e-9) for p in decomp.primitives)

    # driver_keywords parsed + cleaned (distinct from seed_keywords).
    assert decomp.primitives[0].driver_keywords == [
        "mental health",
        "self-reflection",
        "journaling habit",
    ]
    assert decomp.primitives[1].driver_keywords == ["consumer wellness", "health spending"]

    # Exactly one underlying client call.
    assert client.call_count == 1


async def test_decompose_validates_and_sorts_driver_codes(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(_tool_response(_valid_payload()))

    decomp = (await decompose(state, settings=settings, client=client))["decomposition"]

    first = decomp.primitives[0]
    # 99 dropped (out of 1..48), 10 de-duped, result sorted ascending.
    assert first.sybilion_driver_categories == [9, 10]
    assert all(
        1 <= c <= 48 for p in decomp.primitives for c in p.sybilion_driver_categories
    )


async def test_decompose_forces_the_decomposition_tool(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(_tool_response(_valid_payload()))

    await decompose(state, settings=settings, client=client)

    kwargs = client.messages.calls[0]
    assert kwargs["model"] == settings.decompose_model
    assert kwargs["temperature"] == settings.decompose_temperature
    assert kwargs["max_tokens"] == settings.decompose_max_tokens
    assert kwargs["tool_choice"] == {"type": "tool", "name": DECOMPOSITION_TOOL_NAME}
    assert any(t["name"] == DECOMPOSITION_TOOL_NAME for t in kwargs["tools"])


async def test_decompose_reuses_state_idea_id(settings: Settings) -> None:
    state = CompassState(idea_id="idea_preset", raw_text="something")
    client = FakeAnthropic(_tool_response(_valid_payload()))

    result = await decompose(state, settings=settings, client=client)

    assert result["idea_id"] == "idea_preset"
    assert result["decomposition"].idea_id == "idea_preset"


async def test_decompose_cache_hit_avoids_second_client_call(
    settings: Settings, state: CompassState, tmp_path: Any
) -> None:
    cache = DiskCache(tmp_path / "cache")
    client = FakeAnthropic(_tool_response(_valid_payload()))

    # First call: miss -> hits the (fake) client, writes the cache.
    first = await decompose(state, settings=settings, client=client, cache=cache)
    assert client.call_count == 1

    # The payload was cached under the right namespace/key (provider-scoped).
    key = decompose_cache_key(state.raw_text, f"anthropic:{settings.decompose_model}")
    assert cache.get_json("decompose", key) is not None

    # Second call with a client that would EXPLODE if called: must not be called.
    exploding = FakeAnthropic(AssertionError("client must not be called on cache hit"))
    second = await decompose(state, settings=settings, client=exploding, cache=cache)

    assert exploding.call_count == 0
    assert second["decomposition"] == first["decomposition"]
    assert second["idea_id"] == first["idea_id"]


async def test_decompose_no_cache_calls_client_each_time(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(_tool_response(_valid_payload()))
    await decompose(state, settings=settings, client=client)
    await decompose(state, settings=settings, client=client)
    assert client.call_count == 2


async def test_decompose_malformed_payload_missing_primitives_raises(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(_tool_response({"not_primitives": []}))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client)


async def test_decompose_too_few_primitives_raises(
    settings: Settings, state: CompassState
) -> None:
    payload = {
        "primitives": [
            {
                "id": "solo",
                "label": "Solo",
                "weight": 1.0,
                "seed_keywords": ["a one", "b two", "c three"],
                "sybilion_driver_categories": [9],
            }
        ]
    }
    client = FakeAnthropic(_tool_response(payload))
    with pytest.raises(DecomposeError):  # contract needs >= 2 primitives
        await decompose(state, settings=settings, client=client)


async def test_decompose_too_few_keywords_raises(
    settings: Settings, state: CompassState
) -> None:
    payload = _valid_payload()
    payload["primitives"][0]["seed_keywords"] = ["only one keyword"]
    client = FakeAnthropic(_tool_response(payload))
    with pytest.raises(DecomposeError):  # contract needs >= 3 distinct keywords
        await decompose(state, settings=settings, client=client)


async def test_decompose_no_valid_driver_codes_raises(
    settings: Settings, state: CompassState
) -> None:
    payload = _valid_payload()
    # All codes out of the 1..48 range -> validate_driver_categories raises DecomposeError.
    payload["primitives"][0]["sybilion_driver_categories"] = [0, 99, -5]
    client = FakeAnthropic(_tool_response(payload))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client)


async def test_decompose_no_tool_use_block_raises(
    settings: Settings, state: CompassState
) -> None:
    # Response contains only a text block, no emit_decomposition tool_use.
    client = FakeAnthropic(_Response([_Block(type="text")]))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client)


async def test_decompose_empty_content_raises(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(_Response([]))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client)


async def test_decompose_tool_input_not_dict_raises(
    settings: Settings, state: CompassState
) -> None:
    bad = _Response([_Block(type="tool_use", name=DECOMPOSITION_TOOL_NAME, input="oops")])
    client = FakeAnthropic(bad)
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client)


async def test_decompose_sdk_failure_becomes_decompose_error(
    settings: Settings, state: CompassState
) -> None:
    client = FakeAnthropic(RuntimeError("network exploded"))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client)


async def test_decompose_does_not_cache_on_failure(
    settings: Settings, state: CompassState, tmp_path: Any
) -> None:
    cache = DiskCache(tmp_path / "cache")
    client = FakeAnthropic(_tool_response({"not_primitives": []}))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=settings, client=client, cache=cache)

    key = decompose_cache_key(state.raw_text, f"anthropic:{settings.decompose_model}")
    assert cache.get_json("decompose", key) is None


# --------------------------------------------------------------------------- #
# openai_oauth provider (Codex CLI / ChatGPT OAuth) — subprocess never spawned #
# --------------------------------------------------------------------------- #


def test_default_provider_is_openai_oauth() -> None:
    """The default decompose provider is the OpenAI ChatGPT-OAuth (Codex) path."""
    assert Settings().decompose_provider == "openai_oauth"


async def test_decompose_openai_oauth_returns_valid_decomposition(
    openai_settings: Settings, state: CompassState
) -> None:
    codex = FakeCodex(_valid_payload())

    result = await decompose(state, settings=openai_settings, client=codex)

    decomp = result["decomposition"]
    assert isinstance(decomp, IdeaDecomposition)
    assert math.isclose(sum(p.weight for p in decomp.primitives), 1.0, abs_tol=1e-9)
    # driver codes still validated/sorted/de-duped (99 dropped).
    assert decomp.primitives[0].sybilion_driver_categories == [9, 10]
    assert codex.call_count == 1
    # The codex call was given the strict JSON schema + a prompt, no anthropic model.
    call = codex.calls[0]
    assert call["schema"]["properties"]["primitives"]["items"]["additionalProperties"] is False
    assert "primitives" in call["prompt"].lower()


async def test_decompose_openai_oauth_cache_hit_avoids_second_call(
    openai_settings: Settings, state: CompassState, tmp_path: Any
) -> None:
    cache = DiskCache(tmp_path / "cache")
    codex = FakeCodex(_valid_payload())

    await decompose(state, settings=openai_settings, client=codex, cache=cache)
    assert codex.call_count == 1

    # provider-scoped cache key (openai_model is None -> "default").
    key = decompose_cache_key(state.raw_text, "openai_oauth:default")
    assert cache.get_json("decompose", key) is not None

    exploding = FakeCodex(AssertionError("codex must not be called on cache hit"))
    await decompose(state, settings=openai_settings, client=exploding, cache=cache)
    assert exploding.call_count == 0


async def test_decompose_openai_oauth_malformed_payload_raises(
    openai_settings: Settings, state: CompassState
) -> None:
    codex = FakeCodex({"not_primitives": []})
    with pytest.raises(DecomposeError):
        await decompose(state, settings=openai_settings, client=codex)


async def test_decompose_openai_oauth_codex_error_propagates(
    openai_settings: Settings, state: CompassState
) -> None:
    codex = FakeCodex(CodexError("codex exec exited 1: not logged in"))
    with pytest.raises(CodexError):
        await decompose(state, settings=openai_settings, client=codex)


# --------------------------------------------------------------------------- #
# bedrock provider (AWS Bedrock via AsyncAnthropicBedrock) — no AWS/boto3 call  #
# --------------------------------------------------------------------------- #


def test_default_provider_unchanged_by_bedrock_support() -> None:
    """Adding the bedrock provider must not change the default (still openai_oauth)."""
    assert Settings(_env_file=None).decompose_provider == "openai_oauth"


def test_bedrock_settings_have_sane_defaults() -> None:
    """The bedrock provider resolves to a non-empty Claude model id + lazy region.

    The exact model id is deployment-specific (configurable via BEDROCK_MODEL), so we
    assert it is a plausible Anthropic/Claude Bedrock id rather than pinning a literal.
    """
    settings = Settings(_env_file=None, decompose_provider="bedrock")
    assert settings.decompose_provider == "bedrock"
    assert isinstance(settings.bedrock_model, str) and settings.bedrock_model
    assert "anthropic" in settings.bedrock_model.lower() or "claude" in settings.bedrock_model.lower()
    # aws_region defaults to None so the runtime falls back to AWS_REGION (Lambda).
    assert settings.aws_region is None


async def test_decompose_bedrock_returns_valid_decomposition(
    bedrock_settings: Settings, state: CompassState
) -> None:
    client = FakeBedrock(_tool_response(_valid_payload()))

    result = await decompose(state, settings=bedrock_settings, client=client)

    assert set(result) == {"idea_id", "decomposition"}
    decomp = result["decomposition"]
    assert isinstance(decomp, IdeaDecomposition)

    assert result["idea_id"] == decomp.idea_id
    assert decomp.idea_id.startswith("idea_")
    assert decomp.raw_text == state.raw_text

    # Weights normalized to sum ~1 (0.6 + 0.6 -> 0.5 each).
    total = sum(p.weight for p in decomp.primitives)
    assert math.isclose(total, 1.0, abs_tol=1e-9)
    assert all(math.isclose(p.weight, 0.5, abs_tol=1e-9) for p in decomp.primitives)

    # driver codes validated/sorted/de-duped (99 dropped, 10 de-duped).
    assert decomp.primitives[0].sybilion_driver_categories == [9, 10]

    # Exactly one underlying (fake) Bedrock call — no AWS touched.
    assert client.call_count == 1


async def test_decompose_bedrock_forces_the_tool_with_bedrock_model(
    bedrock_settings: Settings, state: CompassState
) -> None:
    client = FakeBedrock(_tool_response(_valid_payload()))

    await decompose(state, settings=bedrock_settings, client=client)

    kwargs = client.messages.calls[0]
    # Bedrock uses settings.bedrock_model (NOT the Anthropic decompose_model).
    assert kwargs["model"] == bedrock_settings.bedrock_model
    assert kwargs["model"] != bedrock_settings.decompose_model
    assert kwargs["temperature"] == bedrock_settings.decompose_temperature
    assert kwargs["max_tokens"] == bedrock_settings.decompose_max_tokens
    assert kwargs["tool_choice"] == {"type": "tool", "name": DECOMPOSITION_TOOL_NAME}
    assert any(t["name"] == DECOMPOSITION_TOOL_NAME for t in kwargs["tools"])


async def test_decompose_bedrock_cache_key_is_provider_scoped(
    bedrock_settings: Settings, state: CompassState, tmp_path: Any
) -> None:
    cache = DiskCache(tmp_path / "cache")
    client = FakeBedrock(_tool_response(_valid_payload()))

    first = await decompose(
        state, settings=bedrock_settings, client=client, cache=cache
    )
    assert client.call_count == 1

    # Cache key is provider-scoped to bedrock:<bedrock_model>.
    key = decompose_cache_key(
        state.raw_text, f"bedrock:{bedrock_settings.bedrock_model}"
    )
    assert cache.get_json("decompose", key) is not None

    # It is NOT stored under the anthropic-scoped key (provider isolation): the
    # same idea on the anthropic provider would miss and re-call its own client.
    anthropic_key = decompose_cache_key(
        state.raw_text, f"anthropic:{bedrock_settings.decompose_model}"
    )
    assert cache.get_json("decompose", anthropic_key) is None

    # Second call with a client that EXPLODES if used: cache hit must skip it.
    exploding = FakeBedrock(AssertionError("bedrock must not be called on cache hit"))
    second = await decompose(
        state, settings=bedrock_settings, client=exploding, cache=cache
    )
    assert exploding.call_count == 0
    assert second["decomposition"] == first["decomposition"]
    assert second["idea_id"] == first["idea_id"]


async def test_decompose_bedrock_sdk_failure_becomes_decompose_error(
    bedrock_settings: Settings, state: CompassState
) -> None:
    client = FakeBedrock(RuntimeError("bedrock InvokeModel exploded"))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=bedrock_settings, client=client)


async def test_decompose_bedrock_no_tool_use_block_raises(
    bedrock_settings: Settings, state: CompassState
) -> None:
    client = FakeBedrock(_Response([_Block(type="text")]))
    with pytest.raises(DecomposeError):
        await decompose(state, settings=bedrock_settings, client=client)
