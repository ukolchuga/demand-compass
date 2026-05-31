"""Web layer for Demand Compass (DEPLOY.md §2/§3).

A single FastAPI application serves both the vanilla-JS SPA and the JSON/SSE API.
The same :data:`demand_compass.web.api.app` is reused by the Lambda (wrapped with
Mangum in :mod:`demand_compass.web.lambda_handler`) and by local ``compass serve``
(uvicorn), so deployed and local behaviour stay in lockstep.
"""

from __future__ import annotations
