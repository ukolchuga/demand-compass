"""Supply-estimate node (SPEC §8.5 — v1 stub).

In v1 the supply axis is intentionally stubbed: every market gets a neutral
``supply_density`` constant (``settings.neutral_supply_density``, locked at 0.5)
so the asymmetry scorer runs unchanged while the product remains demand-only.
v2 will replace this with real competitor/funding density signals. Every run
must label this limitation, so the node also appends a flag advertising it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from demand_compass.config import Settings
    from demand_compass.contracts import CompassState

log = logging.getLogger(__name__)

SUPPLY_STUB_FLAG = "supply: v1 neutral stub (0.5) — ranking is demand-only"


async def supply_estimate(state: CompassState, *, settings: Settings) -> dict[str, Any]:
    """Assign a neutral supply density to every market (SPEC §8.5 v1 stub).

    Args:
        state: Current pipeline state; ``state.markets`` supplies the markets to
            score and ``state.flags`` is preserved (appended to, never dropped).
        settings: Process settings; ``neutral_supply_density`` (0.5) is used as
            the constant supply density for every market.

    Returns:
        A partial state update ``{"supply": ..., "flags": ...}`` where ``supply``
        maps each market's ISO alpha-2 code to the neutral density, and ``flags``
        is the existing flags plus the v1 demand-only limitation note.
    """
    supply: dict[str, float] = {
        market.iso_alpha2: settings.neutral_supply_density for market in state.markets
    }
    log.info(
        "supply_estimate: neutral stub %.2f assigned to %d market(s)",
        settings.neutral_supply_density,
        len(supply),
    )
    return {"supply": supply, "flags": state.flags + [SUPPLY_STUB_FLAG]}
