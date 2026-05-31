"""AWS Lambda entrypoint for the Demand Compass web app (DEPLOY.md §3).

Wraps the shared FastAPI :data:`~demand_compass.web.api.app` with Mangum so the same
application that serves local ``compass serve`` also runs behind the Lambda Function
URL. ``lifespan="off"`` because the app declares no startup/shutdown hooks and Lambda
has no persistent process to run them in.

SST handler string (DEPLOY.md §7): ``src/demand_compass/web/lambda_handler.handler``.
"""

from __future__ import annotations

from mangum import Mangum

from demand_compass.web.api import app

#: Lambda handler — ``event``/``context`` in, API Gateway / Function URL response out.
handler = Mangum(app, lifespan="off")
