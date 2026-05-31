"""decompose stage (SPEC §8.1) — the load-bearing LLM node.

Takes the free-text ``raw_text`` and asks an LLM to reconstruct it as 2-4 weighted
:class:`~demand_compass.contracts.CategoryPrimitive` s, each with a 3-20 keyword
Google-Trends basket and >=1 Sybilion *driver category* code. Three providers are
supported (``settings.decompose_provider``): ``openai_oauth`` (default) routes the
call through the Codex CLI's ChatGPT OAuth session with the final message
constrained to a JSON Schema; ``anthropic`` forces the Anthropic Messages API
through the ``emit_decomposition`` tool; and ``bedrock`` runs that same tool-forced
Messages call against AWS Bedrock (``AsyncAnthropicBedrock``, authenticated by the
Lambda's IAM role — no API key). The prompt keeps the two "category" concepts
strictly separate (SPEC §2):

* **app-demand primitive** — what we forecast; sourced from Google Trends.
* **Sybilion driver category** — one of 48 macro families (Appendix B) that biases
  which external datasets Sybilion uses to *explain* the forecast.

The model is forced to answer through an Anthropic tool call so the payload is
already structured JSON; we then coerce it into ``IdeaDecomposition`` (whose
validators enforce the 2-4 primitive / >=3 keyword / >=1 driver / weights~1 rules).

Decompositions are cached by ``decompose_cache_key(raw_text, model)`` so the same
idea against the same model reproduces the same ranking (SPEC §12).
"""

from __future__ import annotations

import logging
import json
from typing import TYPE_CHECKING, Any, cast

import httpx

from .. import catalog
from ..cache import DiskCache, decompose_cache_key
from ..clients.codex import CodexClient
from ..contracts import CategoryPrimitive, IdeaDecomposition, make_idea_id
from ..exceptions import DecomposeError

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime here
    from anthropic.types import MessageParam, ToolParam

    from ..config import Settings

log = logging.getLogger(__name__)

#: Name of the Anthropic tool the model is forced to call.
DECOMPOSITION_TOOL_NAME = "emit_decomposition"

#: Cache namespace for decomposition payloads (mirrors INTERFACES.md).
CACHE_NAMESPACE = "decompose"


def decomposition_tool_schema() -> dict[str, Any]:
    """Anthropic tool definition mirroring :class:`IdeaDecomposition`.

    The model is forced to call this single tool (``tool_choice`` of type
    ``tool``), so its ``input`` arrives as a structured dict matching the
    ``primitives`` shape the contract expects.
    """
    return {
        "name": DECOMPOSITION_TOOL_NAME,
        "description": (
            "Emit the structured decomposition of the app idea into 2-4 weighted "
            "app-demand primitives. Call this exactly once."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "primitives": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 4,
                    "description": (
                        "2 to 4 weighted app-demand primitives the idea decomposes "
                        "into. Weights should sum to roughly 1.0."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": (
                                    "Short snake_case identifier for the primitive, "
                                    "e.g. 'ai_journaling'."
                                ),
                            },
                            "label": {
                                "type": "string",
                                "description": (
                                    "Human-readable name of the app-demand primitive, "
                                    "e.g. 'AI journaling'."
                                ),
                            },
                            "weight": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                                "description": (
                                    "Soft membership weight in [0,1]; weights across "
                                    "all primitives sum to ~1."
                                ),
                            },
                            "seed_keywords": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 20,
                                "items": {"type": "string"},
                                "description": (
                                    "3 to 20 distinct Google-Trends-friendly search "
                                    "terms for this primitive (the demand series)."
                                ),
                            },
                            "driver_keywords": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 12,
                                "items": {"type": "string"},
                                "description": (
                                    "3 to 12 DOMAIN / economic 'driver-hint' terms naming "
                                    "the macro, consumer, demographic, or sector forces that "
                                    "DRIVE demand for this category (e.g. for meditation: "
                                    "'mental health', 'consumer health spending', 'stress', "
                                    "'wellness industry'). These anchor Sybilion's search "
                                    "for explanatory datasets — NOT literal app-search terms."
                                ),
                            },
                            "sybilion_driver_categories": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 48,
                                },
                                "description": (
                                    "1+ Sybilion driver-category codes (1..48 from "
                                    "Appendix B) that should bias the explanatory "
                                    "datasets. These do NOT identify the series."
                                ),
                            },
                        },
                        "required": [
                            "id",
                            "label",
                            "weight",
                            "seed_keywords",
                            "driver_keywords",
                            "sybilion_driver_categories",
                        ],
                    },
                }
            },
            "required": ["primitives"],
        },
    }


def decomposition_json_schema() -> dict[str, Any]:
    """Strict JSON Schema for the decomposition (for OpenAI ``--output-schema``).

    Same shape as :func:`decomposition_tool_schema`'s ``input_schema`` but with
    ``additionalProperties: false`` at the object levels, as structured-output
    backends expect. Used to constrain the Codex (OpenAI OAuth) final message.
    """
    inner = decomposition_tool_schema()["input_schema"]
    item = inner["properties"]["primitives"]["items"]
    strict_item = {**item, "additionalProperties": False}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "primitives": {
                **inner["properties"]["primitives"],
                "items": strict_item,
            }
        },
        "required": ["primitives"],
    }


def _driver_catalog_block() -> str:
    """Render the 48 driver-category names as a numbered reference block."""
    lines = [
        f"{code:>2}: {name}"
        for code, name in sorted(catalog.DRIVER_CATEGORIES.items())
    ]
    return "\n".join(lines)


def _heuristic_block() -> str:
    """Render the starter primitive -> driver-category heuristic table."""
    lines = [
        f"- {primitive}: {', '.join(str(c) for c in codes)}"
        for primitive, codes in catalog.PRIMITIVE_DRIVER_HEURISTIC.items()
    ]
    return "\n".join(lines)


def build_decompose_messages(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Build the ``(system_prompt, messages)`` pair for the decompose call.

    The system prompt teaches the model the app-demand-primitive vs
    Sybilion-driver-category distinction, embeds the 48 driver-category names and
    the starter heuristic table, and states the structural constraints. The single
    user message carries the raw idea.
    """
    system_prompt = (
        "You are the decomposition stage of Demand Compass, a market-timing engine. "
        "Given a free-text app idea, you reconstruct it as 2 to 4 weighted "
        "APP-DEMAND PRIMITIVES, each backed by a basket of Google-Trends search "
        "terms and tagged with the relevant Sybilion DRIVER CATEGORIES.\n"
        "\n"
        "Two 'category' concepts that must NEVER be conflated:\n"
        "1. APP-DEMAND PRIMITIVE — what we forecast (e.g. 'AI journaling', "
        "'wellness', 'dev tools'). It is defined by a basket of Google Trends "
        "search keywords and IS the input demand series.\n"
        "2. SYBILION DRIVER CATEGORY — one of 48 macro families (Health, Services, "
        "Income & consumption, Financial Data, ...). Passed in filters.categories "
        "only to bias which external datasets Sybilion uses to EXPLAIN the forecast. "
        "It does NOT identify or name your series.\n"
        "\n"
        "Decomposition principles (SPEC §8.1):\n"
        "- Use SOFT membership, not hard assignment. The best ideas sit BETWEEN "
        "categories; a novel idea with no search history of its own is reconstructed "
        "from its established, well-tracked primitives.\n"
        "- Emit 2 to 4 primitives. Their weights are in [0,1] and should sum to ~1.\n"
        "- Each primitive needs 3 to 20 distinct, Google-Trends-friendly seed "
        "keywords (real search terms people type, not marketing copy).\n"
        "- Each primitive needs 3 to 12 'driver_keywords': DOMAIN / economic terms "
        "naming the macro, consumer, demographic, or sector forces that DRIVE demand "
        "for this category (e.g. for meditation: 'mental health', 'consumer health "
        "spending', 'stress', 'wellness industry'). These anchor the search for "
        "explanatory datasets and are DISTINCT from the literal seed search terms.\n"
        "- Each primitive needs at least one Sybilion driver-category code chosen "
        "from the 1..48 list below.\n"
        "\n"
        "The 48 Sybilion driver categories (code: name) — pick driver codes ONLY "
        "from this list:\n"
        f"{_driver_catalog_block()}\n"
        "\n"
        "Starter primitive -> driver-category heuristic (generalize from it, do not "
        "copy blindly):\n"
        f"{_heuristic_block()}\n"
        "\n"
        f"Answer by calling the `{DECOMPOSITION_TOOL_NAME}` tool exactly once with "
        "the structured decomposition. Do not write prose."
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Decompose this app idea into weighted app-demand primitives:\n\n"
                f"{raw_text}"
            ),
        }
    ]
    return system_prompt, messages


def build_decompose_prompt(raw_text: str) -> str:
    """Flatten the system + user content into one prompt for the Codex (OpenAI) path.

    ``codex exec`` takes a single prompt (no separate system role), and the JSON
    shape is enforced out-of-band via ``--output-schema``. This concatenates the
    same instruction block and idea, then reinforces "JSON only, no tools".
    """
    system_prompt, messages = build_decompose_messages(raw_text)
    user_content = str(messages[0]["content"])
    return (
        f"{system_prompt}\n\n{user_content}\n\n"
        "Return ONLY a JSON object matching the provided schema, of the form "
        '{"primitives": [...]}. Do not run any commands, do not read or write files, '
        "do not explain — output just the JSON object."
    )


def _extract_tool_input(response: Any) -> dict[str, Any]:
    """Find the forced ``emit_decomposition`` tool_use block and return its input."""
    content = getattr(response, "content", None)
    if not content:
        raise DecomposeError("Anthropic response had no content blocks")
    for block in content:
        if getattr(block, "type", None) == "tool_use" and (
            getattr(block, "name", None) == DECOMPOSITION_TOOL_NAME
        ):
            tool_input = getattr(block, "input", None)
            if not isinstance(tool_input, dict):
                raise DecomposeError(
                    f"tool_use input was {type(tool_input).__name__}, expected dict"
                )
            return tool_input
    raise DecomposeError(
        f"no `{DECOMPOSITION_TOOL_NAME}` tool_use block in Anthropic response"
    )


def parse_decomposition(
    raw_text: str, idea_id: str, payload: dict[str, Any]
) -> IdeaDecomposition:
    """Coerce a tool-call ``payload`` into a validated :class:`IdeaDecomposition`.

    Driver-category codes are funneled through
    :func:`catalog.validate_driver_categories` (range-check + dedupe + sort) before
    the contract validators run. Any structural or contract failure is re-raised as
    :class:`~demand_compass.exceptions.DecomposeError`.
    """
    raw_primitives = payload.get("primitives")
    if not isinstance(raw_primitives, list):
        raise DecomposeError(
            "decomposition payload missing a 'primitives' list "
            f"(got keys: {sorted(payload.keys())})"
        )

    primitives: list[CategoryPrimitive] = []
    for index, raw in enumerate(raw_primitives):
        if not isinstance(raw, dict):
            raise DecomposeError(
                f"primitive #{index} was {type(raw).__name__}, expected an object"
            )
        codes_in = raw.get("sybilion_driver_categories")
        if not isinstance(codes_in, list):
            raise DecomposeError(
                f"primitive #{index} missing 'sybilion_driver_categories' list"
            )
        try:
            codes = catalog.validate_driver_categories(codes_in)
        except DecomposeError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize to DecomposeError
            raise DecomposeError(
                f"primitive #{index} driver categories invalid: {exc}"
            ) from exc
        try:
            primitives.append(
                CategoryPrimitive(
                    id=str(raw.get("id", "")),
                    label=str(raw.get("label", "")),
                    weight=float(raw.get("weight", 0.0)),
                    seed_keywords=list(raw.get("seed_keywords", [])),
                    driver_keywords=list(raw.get("driver_keywords") or []),
                    sybilion_driver_categories=codes,
                )
            )
        except DecomposeError:
            raise
        except Exception as exc:  # noqa: BLE001 - pydantic/coercion -> DecomposeError
            raise DecomposeError(
                f"primitive #{index} failed contract validation: {exc}"
            ) from exc

    try:
        return IdeaDecomposition(
            idea_id=idea_id, raw_text=raw_text, primitives=primitives
        )
    except Exception as exc:  # noqa: BLE001 - pydantic -> DecomposeError
        raise DecomposeError(f"decomposition failed contract validation: {exc}") from exc


async def decompose(
    state: Any,
    *,
    settings: Settings,
    client: Any | None = None,
    cache: DiskCache | None = None,
) -> dict[str, Any]:
    """Decompose ``state.raw_text`` into a validated :class:`IdeaDecomposition`.

    Resolves the ``idea_id`` (reusing ``state.idea_id`` or deriving it from the raw
    text), then returns a cached decomposition if one exists for this
    ``(raw_text, provider, model)``. Otherwise it calls the configured provider:

    * ``openai_oauth`` (default) — the Codex CLI's ChatGPT OAuth session, with the
      final message constrained to the decomposition JSON Schema (no API key).
    * ``anthropic`` — the Anthropic Messages API, forced through the
      ``emit_decomposition`` tool.
    * ``bedrock`` — the same tool-forced Messages call against AWS Bedrock
      (``AsyncAnthropicBedrock``); credentials come from the IAM role (no API key).

    The structured payload is parsed into a contract-valid ``IdeaDecomposition`` and
    cached.

    Args:
        state: The current :class:`CompassState` (read for ``idea_id`` / ``raw_text``).
        settings: Process-wide settings (provider, model, API key, codex binary).
        client: An injected provider client — a :class:`CodexClient` (openai_oauth),
            ``anthropic.AsyncAnthropic`` (anthropic), or
            ``anthropic.AsyncAnthropicBedrock`` (bedrock). If ``None`` one is built
            from ``settings`` (injected clients are used directly, never closed).
        cache: An injected :class:`DiskCache`; if ``None`` decompositions are not
            persisted between runs.

    Returns:
        ``{"idea_id": idea_id, "decomposition": IdeaDecomposition}``.

    Raises:
        DecomposeError: If the model output cannot be parsed into a contract-valid
            :class:`IdeaDecomposition`.
        CodexError: If the Codex CLI itself fails (openai_oauth provider).
    """
    raw_text: str = state.raw_text
    idea_id: str = state.idea_id or make_idea_id(raw_text)
    provider = settings.decompose_provider
    if provider == "openai_oauth":
        model = settings.openai_model
    elif provider == "bedrock":
        model = settings.bedrock_model
    elif provider == "google":
        model = settings.google_model
    else:
        model = settings.decompose_model
    cache_key = decompose_cache_key(raw_text, f"{provider}:{model or 'default'}")
    log.info("decompose: provider=%s model=%s", provider, model or "<default>")

    if cache is not None:
        cached = cache.get_json(CACHE_NAMESPACE, cache_key)
        if cached is not None:
            decomposition = parse_decomposition(raw_text, idea_id, cached)
            log.info(
                "decompose: cache hit — %d primitive(s)",
                len(decomposition.primitives),
            )
            return {"idea_id": idea_id, "decomposition": decomposition}

    log.info("decompose: cache miss — calling provider %s", provider)

    if provider == "openai_oauth":
        payload = await _decompose_openai_oauth(raw_text, settings, client)
    elif provider == "anthropic":
        payload = await _decompose_anthropic(raw_text, settings, client)
    elif provider == "bedrock":
        payload = await _decompose_bedrock(raw_text, settings, client)
    elif provider == "google":
        payload = await _decompose_google(raw_text, settings, client)
    else:  # pragma: no cover - guarded by the Literal type on Settings
        raise DecomposeError(f"unknown decompose_provider {provider!r}")

    decomposition = parse_decomposition(raw_text, idea_id, payload)

    log.info(
        "decompose: built %d primitive(s): %s",
        len(decomposition.primitives),
        ", ".join(p.id for p in decomposition.primitives),
    )

    if cache is not None:
        cache.set_json(CACHE_NAMESPACE, cache_key, payload)

    return {"idea_id": idea_id, "decomposition": decomposition}


async def _decompose_openai_oauth(
    raw_text: str, settings: Settings, client: Any | None
) -> dict[str, Any]:
    """Get the decomposition payload via the Codex CLI (OpenAI ChatGPT OAuth)."""
    codex = (
        client
        if client is not None
        else CodexClient(
            codex_bin=settings.codex_bin,
            model=settings.openai_model,
            timeout=settings.codex_timeout_seconds,
        )
    )
    prompt = build_decompose_prompt(raw_text)
    schema = decomposition_json_schema()
    # CodexError (a CompassError) propagates as-is; it is informative on its own.
    return await codex.complete_structured(prompt, schema=schema, model=settings.openai_model)


async def _decompose_anthropic(
    raw_text: str, settings: Settings, client: Any | None
) -> dict[str, Any]:
    """Get the decomposition payload via the Anthropic Messages API (tool-forced)."""
    system_prompt, messages = build_decompose_messages(raw_text)
    tool = decomposition_tool_schema()

    own_client = client is None
    if client is None:
        from anthropic import AsyncAnthropic

        active_client: Any = AsyncAnthropic(api_key=settings.anthropic_api_key)
    else:
        active_client = client

    try:
        response = await active_client.messages.create(
            model=settings.decompose_model,
            max_tokens=settings.decompose_max_tokens,
            temperature=settings.decompose_temperature,
            system=system_prompt,
            messages=cast("list[MessageParam]", messages),
            tools=[cast("ToolParam", tool)],
            tool_choice={"type": "tool", "name": DECOMPOSITION_TOOL_NAME},
        )
    except DecomposeError:
        raise
    except Exception as exc:  # noqa: BLE001 - any SDK failure -> DecomposeError
        raise DecomposeError(f"Anthropic decompose call failed: {exc}") from exc
    finally:
        if own_client:
            await active_client.close()

    return _extract_tool_input(response)


async def _decompose_bedrock(
    raw_text: str, settings: Settings, client: Any | None
) -> dict[str, Any]:
    """Get the decomposition payload via AWS Bedrock (tool-forced Messages API).

    Mirrors :func:`_decompose_anthropic` but talks to Bedrock through
    ``anthropic.AsyncAnthropicBedrock``. When ``client`` is ``None`` a client is
    built from ``settings.aws_region`` (``None`` -> the ``AWS_REGION`` env var) and
    boto3 resolves credentials from the Lambda's IAM role — no API key is used.
    ``settings.bedrock_model`` selects the model id. Bedrock returns the same
    ``tool_use`` content blocks, so :func:`_extract_tool_input` applies unchanged.
    """
    system_prompt, messages = build_decompose_messages(raw_text)
    tool = decomposition_tool_schema()

    own_client = client is None
    if client is None:
        from anthropic import AsyncAnthropicBedrock

        active_client: Any = AsyncAnthropicBedrock(aws_region=settings.aws_region)
    else:
        active_client = client

    try:
        response = await active_client.messages.create(
            model=settings.bedrock_model,
            max_tokens=settings.decompose_max_tokens,
            temperature=settings.decompose_temperature,
            system=system_prompt,
            messages=cast("list[MessageParam]", messages),
            tools=[cast("ToolParam", tool)],
            tool_choice={"type": "tool", "name": DECOMPOSITION_TOOL_NAME},
        )
    except DecomposeError:
        raise
    except Exception as exc:  # noqa: BLE001 - any SDK failure -> DecomposeError
        raise DecomposeError(f"Bedrock decompose call failed: {exc}") from exc
    finally:
        if own_client:
            await active_client.close()

    return _extract_tool_input(response)

async def _decompose_google(
    raw_text: str, settings: Settings, client: Any | None
) -> dict[str, Any]:
    """Get the decomposition payload via the Google Gemini API (REST structured output)."""
    if not settings.google_api_key:
        raise DecomposeError("GOOGLE_API_KEY is required for the google provider")

    prompt = build_decompose_prompt(raw_text)
    schema = decomposition_tool_schema()["input_schema"]

    # Gemini API expects a specific JSON structure for its REST endpoint.
    # Endpoint: https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.google_model}:generateContent?key={settings.google_api_key}"

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema,
            "temperature": settings.decompose_temperature,
        },
    }

    async with httpx.AsyncClient(timeout=settings.codex_timeout_seconds) as client:
        try:
            r = await client.post(url, json=payload)
            if r.status_code != 200:
                raise DecomposeError(f"Gemini API error ({r.status_code}): {r.text}")
            
            body = r.json()
            # Extract the text content from Gemini's response structure
            try:
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            except (KeyError, IndexError) as exc:
                raise DecomposeError(f"Gemini response structure invalid: {exc}") from exc

        except Exception as exc:
            if isinstance(exc, DecomposeError):
                raise
            raise DecomposeError(f"Google Gemini decompose call failed: {exc}") from exc
