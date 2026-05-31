# REPORT — Demand Compass

## TL;DR
Demand Compass takes a free-text app idea and returns a ranked list of markets to enter. It forecasts category demand waves (via Sybilion) against market supply saturation to identify "rising demand × thin supply" opportunities.

## Problem
App founders and product teams often pick their launch markets based on gut feeling, home-market bias, or raw population size. This ignores the two most critical factors for early traction: **timing** (is the category demand rising or fading?) and **saturation** (is the supply already too thick?). There is currently no automated way to bridge the gap between a "vague app idea" and a "hard forecast of market momentum".

## Approach
Our architecture follows a strictly typed LangGraph pipeline:
- **Decomposition (LLM)**: Breaks a novel idea into 2–4 established "demand primitives" (e.g., "AI journaling" → "Wellness" + "Personal Productivity"). This solves the cold-start problem for new concepts.
- **Series Building**: Pulls 20-year monthly historical interest for these primitives from Google Trends (via Apify) across specific ISO regions (DE, AT, CH, UK, US, NL).
- **Sybilion Forecasting**: Submits the gapless historical series to Sybilion's engine to project the next 6 months, including P10/P90 uncertainty bands and macro-driver attribution.
- **Asymmetry Scoring**: Ranks markets using a weighted composite of demand slope, convexity, driver robustness, and supply density (stubbed to neutral in v1).

## How to run it
1. **Clone the repo.**
2. **Install dependencies**: `pip install -r requirements.txt` (or `uv sync` if you have `uv`).
3. **Environment**: Copy `.env.example` to `.env` and add your `SYBILION_API_KEY`, `APIFY_TOKEN`, and `ANTHROPIC_API_KEY`.
4. **Execute**:
   ```bash
   python -m demand_compass.cli run "a personalized AI meditation app for stressed developers"
   ```
   This generates a Markdown report and a JSON data artifact in the `reports/` directory.

## Results
The v1 pipeline successfully identifies momentum shifts that are invisible to raw "current interest" snapshots. For example, a category might have high current volume in the US but a negative slope, while showing accelerating convexity (the "wave") in the UK or Germany. By surfacing uncertainty bands, we allow users to distinguish between "sure bets" and "speculative bets".

## What worked / What didn't
- **Worked**: The "Decomposition" strategy is highly effective at finding proxies for ideas that don't have their own search category yet.
- **Worked**: Sybilion's async polling loop is robust; we handle credit validation locally to avoid burning funds on malformed payloads.
- **Didn't (yet)**: Google Trends data can be extremely noisy for very niche primitives; we mitigate this by requiring a 60-month historical floor.
- **Didn't (yet)**: The supply axis is currently a constant (0.5). True "Asymmetry" requires real competitor counts from App Stores (planned for v2).

## What you'd do with another 36 hours
1. **Real Supply Axis**: Integrate an App Store scraper to count active competitors in the target category/region.
2. **Multi-Source Blend**: Blend Wikipedia pageviews and Registry (npm/PyPI) downloads into the demand series to reduce "search-only" bias.
3. **Trust Ledger**: Implement a "backtest" mode where we hide the last 6 months of history, forecast them, and score ourselves against reality.

## Credits & Dependencies
- **Engine**: [Sybilion API](https://sybilion.dev) (Forecasting & Drivers)
- **Data**: [Apify](https://apify.com) (Google Trends Scraper)
- **LLM**: Anthropic Claude 3.5 Sonnet (via Bedrock/API)
- **Orchestration**: LangGraph, Pydantic, HTTPX
- **Tooling**: `uv` for dependency management, Ruff for linting.
