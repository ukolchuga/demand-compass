"""LangGraph Studio entrypoint.

Exposes a module-level **compiled** graph so `langgraph dev` (LangGraph Studio) can
run the Demand Compass pipeline visually — watch each node execute, inspect and edit
the threaded :class:`~demand_compass.contracts.CompassState` at every step, time-travel,
and re-run. With ``LANGSMITH_TRACING=true`` + ``LANGSMITH_API_KEY`` set, every node and
LLM/tool call is also traced in LangSmith.

Importing this module builds the graph (clients are constructed lazily inside nodes,
so no API keys are needed just to *build* it). NOTE: actually **running** the graph in
Studio executes the real pipeline — it spends DataForSEO + Sybilion credits and calls
the configured decompose provider.

Wired via ``langgraph.json`` (`"./src/demand_compass/studio.py:graph"`); launch with
``uv run langgraph dev`` (requires the ``langgraph-cli[inmem]`` dev dependency).
"""

from __future__ import annotations

from demand_compass.graph import build_graph

# Module-level compiled graph for LangGraph Studio / `langgraph dev`.
graph = build_graph()
