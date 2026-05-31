# DEPLOY — Demand Compass agentic UI on SST v4 (AWS)

Authoritative spec for the deployment build. SST v4 (Ion) facts below are verified
against the current docs. Implement each artifact exactly to this contract.

## Architecture (one Lambda serves UI + API)

```
Browser ── Function URL ──▶  Python Lambda (container)
                              FastAPI app (Mangum handler)
                                ├─ GET  /                      → SPA (StaticFiles)
                                ├─ GET  /api/health
                                ├─ GET  /api/catalog
                                ├─ POST /api/decompose         → LIVE Bedrock decompose (fast)
                                ├─ GET  /api/report/demo       → instant replay (bundled real report)
                                ├─ POST /api/run               → full run (JSON; best-effort on Lambda)
                                └─ GET  /api/run/stream (SSE)  → live stage stream (great on local `compass serve`)
                              decompose → AWS Bedrock (IAM role, no key)
                              secrets   → from `sst secret set`, mapped to env
```

**Why one Lambda (not StaticSite + separate API):** a no-build vanilla SPA served by the
same FastAPI app means same-origin relative `/api/...` calls (no CORS, no API-URL
injection). The container already carries the heavy deps; bundling the small frontend is free.

**Lambda reality (drives UX):** hard 15-min timeout; a full live run (9 Sybilion
forecasts, some multi-minute) can exceed it, and Mangum buffers (no true SSE on Lambda).
So the DEPLOYED app's reliable interactive paths are **`/api/decompose` (live Bedrock,
~10-30s)** and **`/api/report/demo` (instant replay)**; `/api/run` is best-effort (scoped,
may time out). The SSE `/api/run/stream` streams live under local `compass serve` (uvicorn);
on Lambda it degrades to buffered. The UI is built to use all of these gracefully.

---

## 1. Bedrock decompose provider  (src/demand_compass/nodes/decompose.py + config.py)

Add a third provider so decompose runs on AWS Bedrock (the Lambda uses its IAM role; no key).

**config.py** — extend the provider Literal and add Bedrock settings:
```python
decompose_provider: Literal["openai_oauth", "anthropic", "bedrock"] = "openai_oauth"
bedrock_model: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"  # configurable; user enables model access
aws_region: str | None = None  # None -> AWS_REGION env (Lambda provides it)
```

**decompose.py** — add `_decompose_bedrock(raw_text, settings, client)` mirroring
`_decompose_anthropic` but with `anthropic.AsyncAnthropicBedrock` and `settings.bedrock_model`:
```python
from anthropic import AsyncAnthropicBedrock
bedrock = client or AsyncAnthropicBedrock(aws_region=settings.aws_region)  # boto3 creds from role/env
response = await bedrock.messages.create(model=settings.bedrock_model, max_tokens=..., temperature=...,
    system=system_prompt, messages=..., tools=[tool], tool_choice={"type":"tool","name":DECOMPOSITION_TOOL_NAME})
return _extract_tool_input(response)
```
Wire it into `decompose()`'s provider switch (`elif provider == "bedrock": payload = await _decompose_bedrock(...)`).
The `model` used in the cache key becomes `settings.bedrock_model`. Reuse `_extract_tool_input`
(AnthropicBedrock returns the same `tool_use` content blocks). Tests inject a fake bedrock client.

---

## 2. Web backend  (src/demand_compass/web/api.py)

A FastAPI `app` reused by both Lambda (Mangum) and local (uvicorn). Routes:
- `GET /api/health` → `{status, decompose_provider, demand_source}`.
- `GET /api/catalog` → markets + driver categories (from `catalog`; no network).
- `POST /api/decompose {idea}` → run the real decompose node (provider from settings; on the deploy
  that's Bedrock) → `{idea_id, primitives:[{id,label,weight,seed_keywords,driver_keywords,sybilion_driver_categories}]}`.
- `GET /api/report/demo` → load the bundled `web/demo_report.json` (a real prior report) verbatim.
- `POST /api/run {idea, markets?, demand_source?}` → run `graph.run_pipeline`, return `report_json`.
  Catch BudgetExceeded/InsufficientCredits/Config/DemandSource errors → clean JSON error + status code.
- `GET /api/run/stream?idea=...` (SSE via `sse_starlette.EventSourceResponse`) → emit one event per
  pipeline stage as it completes (stage name + payload: decomposition, markets, series/dropped counts,
  forecasts, ranking, final report). Implement by running the nodes in graph order and yielding after each
  (or via `graph.astream`). Each SSE event: `{"event": "<stage>", "data": {...}}`; final event `"done"`.
- Mount the SPA: `app.mount("/", StaticFiles(directory=<web/frontend>, html=True), name="spa")` (after the
  /api routes). CORS middleware allowing localhost for dev.

A module-level `app = create_app()`; `create_app(settings=None)` builds it (DI for tests).

## 3. Lambda handler  (src/demand_compass/web/lambda_handler.py)
```python
from mangum import Mangum
from demand_compass.web.api import app
handler = Mangum(app, lifespan="off")
```
SST handler string: `src/demand_compass/web/lambda_handler.handler`.

## 4. Frontend SPA  (src/demand_compass/web/frontend/{index.html, app.js, styles.css})
A polished, dark, modern **agentic dashboard** (no build step, vanilla JS, ES modules ok; charts via a
CDN lib such as uPlot or Chart.js). Same-origin relative `/api/...` calls. Behavior:
- Header: "Demand Compass", idea input, buttons: **Run (live)**, **Decompose (Bedrock)**, **Replay demo**.
- **Agentic pipeline timeline**: a vertical list of the 7 stages (decompose → resolve → series-build →
  forecast → supply → score → report) with live status (pending ○ / running ⠋ / done ✓) and per-stage
  detail as it arrives (primitives w/ keywords+driver_keywords+categories; markets; series built/dropped;
  forecasts + driver counts; ranking).
- **Results**: ranked market cards — verdict badge (🟢 enter / 🟡 wait / 🔴 skip), composite, demand slope,
  a p50 sparkline/line chart with the p10–p90 band, top drivers (flagged "exploratory / low-confidence"),
  flags. Prominent **"⚠ v1 demand-only"** banner.
- Streaming: connect to `/api/run/stream` via `EventSource`; render stages as events arrive. "Replay demo"
  hits `/api/report/demo` and animates the stages from the cached report. "Decompose" hits `/api/decompose`.
- Must degrade gracefully if the stream buffers (Lambda): still render the final stages/results.

## 5. Demo fixture  (src/demand_compass/web/demo_report.json)
Copy a real prior report (e.g. `reports/idea_10cb5eaa1af0-dataforseo.json`) so `/api/report/demo` and the
default view work instantly with real data, offline, on Lambda.

## 6. CLI  (src/demand_compass/cli.py) — add `serve`
```python
@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    import uvicorn
    uvicorn.run("demand_compass.web.api:app", host=host, port=port, reload=reload)
```

## 7. sst.config.ts  (repo root) — SST v4 / Ion

```ts
/// <reference path="./.sst/platform/config.d.ts" />
export default $config({
  app(input) {
    return { name: "demand-compass", removal: input?.stage === "production" ? "retain" : "remove",
             home: "aws", providers: { aws: { region: "us-east-1" } } };
  },
  async run() {
    // Secrets — set with: sst secret set <Name> <value>
    const sybilion = new sst.Secret("SybilionApiKey");
    const dfsAuth  = new sst.Secret("DataforseoAuthB64");   // base64("login:password")
    const apify    = new sst.Secret("ApifyToken");          // only if DEMAND_SOURCE=google_trends

    const api = new sst.aws.Function("Api", {
      handler: "src/demand_compass/web/lambda_handler.handler",
      runtime: "python3.12",
      python: { container: true },          // heavy deps: numpy, langgraph, boto3, fastapi
      timeout: "900 seconds",
      memory: "3008 MB",
      url: true,
      link: [sybilion, dfsAuth, apify],
      permissions: [{ actions: ["bedrock:InvokeModel"], resources: ["*"] }],
      environment: {
        DECOMPOSE_PROVIDER: "bedrock",
        BEDROCK_MODEL: "anthropic.claude-3-5-sonnet-20241022-v2:0",
        DEMAND_SOURCE: "dataforseo",
        SYBILION_API_KEY: sybilion.value,
        DATAFORSEO_AUTH_B64: dfsAuth.value,
        APIFY_TOKEN: apify.value,
      },
    });
    return { url: api.url };
  },
});
```
Notes: mapping `secret.value` into `environment` lets the existing pydantic-settings `Settings` read them
as env vars with zero code change (the more-secure alternative is `link` + the `sst` Python SDK
`from sst import Resource`). `python.container: true` is required because the zip size limit can't hold
numpy + langgraph + boto3. Add `.sst/` and `sst-env.d.ts` to `.gitignore`.

## 8. Deploy steps (README/docs)
```sh
npm i -g sst                       # or: npx sst@latest
sst secret set SybilionApiKey   <key>
sst secret set DataforseoAuthB64 <base64 login:password>
sst secret set ApifyToken        <token>     # optional
# Enable Bedrock model access for BEDROCK_MODEL in the AWS console (Bedrock → Model access)
sst deploy --stage dev             # prints the Function URL
```
Local dev: `uv run compass serve` → http://127.0.0.1:8000 (true SSE streaming).

## Tests (network/Bedrock mocked)
- `test_decompose.py`: bedrock provider via a fake `AsyncAnthropicBedrock` (same tool_use shape).
- `test_web.py`: FastAPI `TestClient` — /api/health, /api/catalog, /api/decompose (fake bedrock),
  /api/report/demo (bundled fixture), /api/run (monkeypatched run_pipeline), SPA mount serves index.html.
- Lambda handler import + Mangum wrap smoke. `compass serve --help`.
