# Demand Compass

> Idea in → ranked markets out. Forecast the demand waves an app idea would ride
> (via [Sybilion](https://sybilion.dev)) against how saturated each market's supply
> already is, and rank candidate markets by *rising demand × thin supply*.

**v1 is demand-only** — supply is stubbed to a neutral constant. Every report labels
this limitation explicitly. See [`SPEC.md`](SPEC.md) for the full design.

## Pipeline

```
idea → decompose → resolve → series-build → forecast (Sybilion) → score → report
                                          ↘ supply-estimate (v2 stub)
```

`decompose` (LLM) is the only stage with real judgment; everything downstream is
deterministic plumbing.

## Hackathon Requirements

This repository meets all the hackathon criteria:
- **Public & MIT Licensed**: See [LICENSE](LICENSE).
- **README.md**: Setup and run instructions (this file).
- **REPORT.md**: Technical thinking and results are in [REPORT.md](REPORT.md).
- **Dependency Manifest**: See `pyproject.toml` and `requirements.txt`.
- **No Secrets**: Verified and cleaned from git history.

## Setup

```bash
uv sync                      # create the env (Python 3.12, all deps)
cp .env.example .env         # then fill in SYBILION_API_KEY, APIFY_TOKEN
```

The **decompose** stage defaults to the `openai_oauth` provider, which calls your
OpenAI/ChatGPT subscription through the Codex CLI's OAuth session — run `codex login`
once and no API key is needed. To use Anthropic instead, set
`DECOMPOSE_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`.

## Usage

```bash
uv run compass run "an AI dream journal app"     # full pipeline -> JSON + Markdown report
uv run compass run -v "..."                       # + per-stage trace (decompose/series/forecast/...)
uv run compass config                             # effective provider/source/model + config hints
uv run compass auth-check                         # verify Sybilion credentials/balance
uv run compass catalog                            # fetch + show region/category catalog
```

## Observe & debug

```bash
uv run compass config              # one-shot: active provider/source/model + creds + warnings
uv run compass run -v "..."        # structured per-stage log trace to stderr
uv run langgraph dev               # LangGraph Studio — run the graph visually, inspect state per node
```

`langgraph dev` (needs the `langgraph-cli[inmem]` dev dep) opens LangGraph Studio against
the compiled graph in `src/demand_compass/studio.py`. For full tracing of every node +
LLM/tool call, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` (see `.env.example`).
Running the graph in Studio executes the **real** pipeline (spends credits).

## Develop

```bash
uv run pytest          # tests (network is mocked)
uv run ruff check .    # lint
uv run mypy src        # type-check
```

## Web UI & deploy

A FastAPI app (`demand_compass.web.api:app`) serves a vanilla SPA plus the
`/api/...` routes (health, catalog, live Bedrock `decompose`, instant `report/demo`
replay, best-effort `run`, and an SSE `run/stream`). Run it locally with:

```bash
uv run compass serve          # http://127.0.0.1:8000 (true SSE streaming)
```

### Deploy to AWS (SST)

One Python (container) Lambda serves the UI and the API behind a Function URL.
`decompose` runs on AWS Bedrock via the Lambda's IAM role (no key); the other
credentials are stored as SST secrets and mapped into the function's env.

```sh
npm i -g sst                       # or: npx sst@latest
sst secret set SybilionApiKey    <key>
sst secret set DataforseoAuthB64 <base64 login:password>
sst secret set ApifyToken        <token>     # optional (only if DEMAND_SOURCE=google_trends)
# Enable Bedrock model access for BEDROCK_MODEL in the AWS console (Bedrock → Model access)
sst deploy --stage dev             # prints the Function URL
```

The deployed app's reliable interactive paths are `/api/decompose` (live Bedrock,
~10-30s) and `/api/report/demo` (instant replay of the bundled real report);
`/api/run` is best-effort and may hit the 15-min Lambda timeout.

## Cost & safety

Each Sybilion forecast pre-charges **1000 credits**. The run computes
`n_primitives × n_markets × 1000` up front and aborts if it exceeds
`CREDIT_CEILING`. Payloads are validated locally before submission, and HTTP 402
surfaces the top-up link rather than retrying. The Sybilion API contract used to
generate the client lives in [`docs/sybilion-openapi.yaml`](docs/sybilion-openapi.yaml).
