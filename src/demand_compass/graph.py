"""LangGraph wiring for the Demand Compass pipeline (SPEC §5).

Assembles the seven nodes into a single linear state graph threaded through one
typed :class:`~demand_compass.contracts.CompassState` object:

    idea -> decompose -> resolve -> series_build -> forecast
         -> supply_estimate -> asymmetry_score -> report

Nodes follow the dependency-injection pattern from ``docs/INTERFACES.md``: each is
an ``async`` function taking ``state`` plus keyword-only injected deps. This module
binds ``settings`` plus the right clients/cache onto every node with
:func:`functools.partial`, so LangGraph calls them with just ``state``. The clients
themselves are passed through unchanged (a node constructs its own from ``settings``
when its injected client is ``None``).
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any

from langgraph.graph import END, START, StateGraph

from demand_compass import observability
from demand_compass.cache import DiskCache
from demand_compass.config import Settings, get_settings
from demand_compass.contracts import CompassState, make_idea_id
from demand_compass.nodes.decompose import decompose
from demand_compass.nodes.forecast import forecast
from demand_compass.nodes.report import report
from demand_compass.nodes.resolve import resolve
from demand_compass.nodes.score import asymmetry_score
from demand_compass.nodes.series import series_build
from demand_compass.nodes.supply import supply_estimate

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

log = logging.getLogger(__name__)

__all__ = ["build_graph", "run_pipeline"]


def build_graph(
    settings: Settings | None = None,
    *,
    sybilion: Any | None = None,
    trends: Any | None = None,
    anthropic: Any | None = None,
    google: Any | None = None,
    codex: Any | None = None,
    cache: DiskCache | None = None,
) -> CompiledStateGraph:
    """Build and compile the Demand Compass state graph (SPEC §5).

    The seven nodes are wired in a fixed linear order with each node's settings and
    its required clients/cache bound via :func:`functools.partial`. Injected clients
    are passed through verbatim; a node builds its own from ``settings`` only when the
    corresponding dependency is ``None`` (and never closes an injected client).

    Args:
        settings: Process-wide settings; defaults to :func:`get_settings`.
        sybilion: Optional Sybilion client (used by ``resolve`` and ``forecast``).
        trends: Optional Google-Trends/Apify client (used by ``series_build``).
        anthropic: Optional Anthropic client (used by ``decompose`` when the provider
            is ``anthropic``).
        google: Optional Google Generative AI model (used by ``decompose`` when the
            provider is ``google``).
        codex: Optional :class:`~demand_compass.clients.codex.CodexClient` (used by
            ``decompose`` when the provider is ``openai_oauth``).
        cache: Optional :class:`DiskCache`; defaults to ``DiskCache(settings.cache_dir)``.

    Returns:
        The compiled LangGraph graph, ready for ``ainvoke``.
    """
    settings = settings or get_settings()
    cache = cache or DiskCache(settings.cache_dir)

    # decompose's injected client depends on the configured provider.
    if settings.decompose_provider == "anthropic":
        decompose_client = anthropic
    elif settings.decompose_provider == "google":
        decompose_client = google
    else:
        decompose_client = codex

    graph: StateGraph = StateGraph(CompassState)

    graph.add_node(
        "decompose",
        functools.partial(decompose, settings=settings, client=decompose_client, cache=cache),
    )
    graph.add_node(
        "resolve",
        functools.partial(resolve, settings=settings, sybilion=sybilion, cache=cache),
    )
    graph.add_node(
        "series_build",
        functools.partial(series_build, settings=settings, trends=trends, cache=cache),
    )
    graph.add_node(
        "forecast",
        functools.partial(forecast, settings=settings, sybilion=sybilion, cache=cache),
    )
    graph.add_node(
        "supply_estimate",
        functools.partial(supply_estimate, settings=settings),
    )
    graph.add_node(
        "asymmetry_score",
        functools.partial(asymmetry_score, settings=settings),
    )
    graph.add_node(
        "report",
        functools.partial(report, settings=settings),
    )

    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "resolve")
    graph.add_edge("resolve", "series_build")
    graph.add_edge("series_build", "forecast")
    graph.add_edge("forecast", "supply_estimate")
    graph.add_edge("supply_estimate", "asymmetry_score")
    graph.add_edge("asymmetry_score", "report")
    graph.add_edge("report", END)

    return graph.compile()


async def run_pipeline(
    raw_text: str,
    *,
    settings: Settings | None = None,
    sybilion: Any | None = None,
    trends: Any | None = None,
    anthropic: Any | None = None,
    google: Any | None = None,
    codex: Any | None = None,
    cache: DiskCache | None = None,
) -> CompassState:
    """Run the full pipeline for one idea and return the final state (SPEC §5).

    Builds the graph (injecting any provided clients/cache), seeds the initial state
    with a deterministic idea id, and invokes the graph asynchronously. LangGraph
    returns the merged state (often a plain dict), so the result is coerced back into
    a :class:`CompassState` before being returned.

    Args:
        raw_text: The free-text app idea to analyze.
        settings: Process-wide settings; defaults to :func:`get_settings`.
        sybilion: Optional Sybilion client.
        trends: Optional Google-Trends/Apify client.
        anthropic: Optional Anthropic client (anthropic decompose provider).
        google: Optional Google Generative AI model (google decompose provider).
        codex: Optional CodexClient (openai_oauth decompose provider).
        cache: Optional :class:`DiskCache`.

    Returns:
        The final :class:`CompassState` after the report node has run.
    """
    settings = settings or get_settings()

    # Surface the effective (redacted) configuration up front so a run announces
    # which provider/model/source/creds it is actually using — never a secret value.
    # Logging is NOT configured here (libraries must not configure logging); the
    # caller decides verbosity via observability.configure_logging.
    config = observability.effective_config(settings)
    log.info(
        "run config: %s",
        " ".join(f"{key}={value}" for key, value in config.items()),
    )
    for hint in observability.config_hints(settings):
        log.warning("config hint: %s", hint)

    initial = CompassState(idea_id=make_idea_id(raw_text), raw_text=raw_text)
    compiled = build_graph(
        settings,
        sybilion=sybilion,
        trends=trends,
        anthropic=anthropic,
        google=google,
        codex=codex,
        cache=cache,
    )
    result = await compiled.ainvoke(initial)
    return CompassState.model_validate(result)
