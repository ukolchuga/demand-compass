"""Command-line interface (SPEC §10) — Typer app + Rich output.

Exposes the ``compass`` console entry point (``demand_compass.cli:app``) with five
commands:

* ``run`` — decompose an idea, run the full pipeline, write JSON/Markdown reports
  to the output directory, and print a ranked Rich table plus the v1 demand-only note.
  Pass ``--verbose/-v`` for the full INFO stage-by-stage trace (failures still surface
  at WARNING without it).
* ``config`` — print a redacted Rich table of the active provider/model/demand-source
  plus which credentials are present (no secret values), highlighting any actionable
  hints (e.g. the flaky free-tier Apify source while DataForSEO creds sit unused).
* ``auth-check`` — call Sybilion ``/me`` and print user id, tier, and balance.
* ``catalog`` — fetch the live Sybilion catalog and print region/category tables
  alongside any Appendix A/B mismatch warnings.
* ``serve`` — run the FastAPI web app (UI + API) under uvicorn for local dev
  (true SSE streaming); the same app is wrapped by Mangum for the AWS Lambda deploy.

All pipeline work is delegated to :func:`demand_compass.graph.run_pipeline`; this
module is a thin presentation + I/O shell that also surfaces budget / credit /
config errors cleanly with a non-zero exit code.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path  # noqa: TC003 - Typer introspects this annotation at runtime
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console
from rich.table import Table

from demand_compass import observability
from demand_compass.cache import DiskCache
from demand_compass.catalog import check_catalog_against_appendix, fetch_catalog
from demand_compass.clients.sybilion import SybilionClient
from demand_compass.config import get_settings
from demand_compass.exceptions import (
    BudgetExceededError,
    ConfigError,
    InsufficientCreditsError,
)
from demand_compass.graph import run_pipeline

if TYPE_CHECKING:
    from demand_compass.config import Settings
    from demand_compass.contracts import CompassState

#: Env var the full ``run`` pipeline always needs (regardless of provider/source).
BASE_REQUIRED_ENV_KEYS: tuple[str, ...] = ("SYBILION_API_KEY",)

#: Standardised label for the v1 demand-only limitation (printed everywhere).
V1_LIMITATION_NOTE: str = (
    "v1 demand-only: supply is stubbed at a neutral 0.5 — rankings reflect demand "
    "asymmetry, not competitive supply."
)

app = typer.Typer(add_completion=False, help="Demand Compass — idea in, ranked markets out.")
console = Console()


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _missing_env_keys(settings: Settings) -> list[str]:
    """Return the names of required env vars whose settings value is unset/empty.

    Always requires the Sybilion + Apify keys. The decompose stage's requirement
    depends on ``decompose_provider``: ``anthropic`` needs ``ANTHROPIC_API_KEY``,
    while ``openai_oauth`` uses the Codex CLI's ChatGPT OAuth session and needs no key.

    Args:
        settings: The loaded process settings.

    Returns:
        The missing env var names, in declaration order.
    """
    missing = [k for k in BASE_REQUIRED_ENV_KEYS if not getattr(settings, k.lower(), None)]
    # decompose provider: anthropic needs a key; openai_oauth uses the Codex session.
    if settings.decompose_provider == "anthropic" and not settings.anthropic_api_key:
        missing.append("ANTHROPIC_API_KEY")
    # demand source: dataforseo needs the Base64 token OR login+password; else Apify.
    if settings.demand_source == "dataforseo":
        has_creds = bool(settings.dataforseo_auth_b64) or (
            bool(settings.dataforseo_login) and bool(settings.dataforseo_password)
        )
        if not has_creds:
            missing.append("DATAFORSEO_AUTH_B64 (or DATAFORSEO_LOGIN + DATAFORSEO_PASSWORD)")
    elif not settings.apify_token:
        missing.append("APIFY_TOKEN")
    return missing


def _write_reports(state: CompassState, out_dir: Path, fmt: str) -> list[Path]:
    """Write the rendered report(s) for ``state`` to ``out_dir``.

    Writes ``<idea_id>.json`` and/or ``<idea_id>.md`` depending on ``fmt``
    (``"json"`` | ``"md"`` | ``"both"``). The output directory is created if needed.

    Args:
        state: The final pipeline state carrying ``report_json`` / ``report_md``.
        out_dir: Directory the report files are written into.
        fmt: Which artifact(s) to write.

    Returns:
        The paths actually written, in (json, md) order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    idea_id = state.idea_id or "report"
    written: list[Path] = []

    want_json = fmt in {"json", "both"}
    want_md = fmt in {"md", "both"}

    if want_json and state.report_json is not None:
        json_path = out_dir / f"{idea_id}.json"
        json_path.write_text(
            json.dumps(state.report_json, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        written.append(json_path)

    if want_md and state.report_md is not None:
        md_path = out_dir / f"{idea_id}.md"
        md_path.write_text(state.report_md, encoding="utf-8")
        written.append(md_path)

    return written


def _band_repr(market: dict[str, Any]) -> str:
    """Render a market's p10–p90 band at the final forecast horizon as ``lo–hi``.

    Args:
        market: One entry of ``report_json["markets"]``.

    Returns:
        A ``"lo–hi"`` string for the last horizon step, or ``"—"`` if unavailable.
    """
    p10_band = market.get("p10_band") or {}
    p90_band = market.get("p90_band") or {}
    if not isinstance(p10_band, dict) or not isinstance(p90_band, dict):
        return "—"
    if not p10_band or not p90_band:
        return "—"
    lo_key = sorted(p10_band)[-1]
    hi_key = sorted(p90_band)[-1]
    try:
        lo = float(p10_band[lo_key])
        hi = float(p90_band[hi_key])
    except (TypeError, ValueError):
        return "—"
    return f"{lo:.3f}–{hi:.3f}"


def _ranked_markets(report_json: dict[str, Any], max_markets: int | None) -> list[dict[str, Any]]:
    """Return the report's market rows, truncated to ``max_markets`` if given.

    Args:
        report_json: The report payload produced by the report node.
        max_markets: Optional cap on the number of rows to keep.

    Returns:
        The (possibly truncated) list of market dicts.
    """
    markets = report_json.get("markets") or []
    if not isinstance(markets, list):
        return []
    if max_markets is not None and max_markets >= 0:
        return markets[:max_markets]
    return markets


def _render_ranking_table(markets: list[dict[str, Any]]) -> Table:
    """Build the Rich ranking table (rank, market, verdict, composite, slope, band).

    Args:
        markets: The ranked market rows from ``report_json``.

    Returns:
        A populated :class:`rich.table.Table`.
    """
    table = Table(title="Ranked markets (demand-only)")
    table.add_column("#", justify="right", style="bold")
    table.add_column("Market")
    table.add_column("Verdict")
    table.add_column("Composite", justify="right")
    table.add_column("Slope", justify="right")
    table.add_column("p10–p90 band", justify="right")

    for rank, market in enumerate(markets, start=1):
        label = str(market.get("label") or market.get("market") or "?")
        iso = str(market.get("market") or "")
        market_cell = f"{label} ({iso})" if iso else label
        verdict = str(market.get("verdict") or "?")
        composite = market.get("composite_score")
        slope = market.get("demand_slope")
        composite_cell = f"{float(composite):.3f}" if isinstance(composite, (int, float)) else "—"
        slope_cell = f"{float(slope):+.4f}" if isinstance(slope, (int, float)) else "—"
        verdict_style = {
            "enter": "bold green",
            "wait": "yellow",
            "skip": "red",
        }.get(verdict.lower(), "white")
        table.add_row(
            str(rank),
            market_cell,
            f"[{verdict_style}]{verdict}[/{verdict_style}]",
            composite_cell,
            slope_cell,
            _band_repr(market),
        )
    return table


def _fail(message: str, *, code: int = 1) -> None:
    """Print a clean error message and raise ``typer.Exit`` with a non-zero code.

    Args:
        message: The human-readable error to print to stderr.
        code: The process exit code (non-zero).

    Raises:
        typer.Exit: Always, to terminate the command.
    """
    console.print(f"[bold red]Error:[/bold red] {message}")
    raise typer.Exit(code=code)


# --------------------------------------------------------------------------- #
# Commands                                                                     #
# --------------------------------------------------------------------------- #


@app.command()
def run(
    idea: str = typer.Argument(..., help="Free-text app idea, e.g. 'an AI dream journal app'."),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Directory to write reports into (default: settings.report_dir).",
    ),
    fmt: str = typer.Option(
        "both",
        "--fmt",
        "-f",
        help="Report format(s) to write: json | md | both.",
    ),
    max_markets: int | None = typer.Option(
        None,
        "--max-markets",
        "-m",
        help="Only show the top N ranked markets in the printed table.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Emit the full INFO stage-by-stage trace to stderr "
        "(without it, only WARNING+ failures are shown).",
    ),
) -> None:
    """Run the full pipeline for IDEA and write + print a ranked-markets report."""
    # Configure logging up front so the whole run is traced. -v widens to INFO;
    # without it the default WARNING level still surfaces per-keyword fetch failures.
    observability.configure_logging(verbose=verbose)

    if fmt not in {"json", "md", "both"}:
        _fail(f"--fmt must be one of json|md|both (got {fmt!r}).")

    settings = get_settings()
    out_dir = out if out is not None else settings.report_dir

    missing = _missing_env_keys(settings)
    if missing:
        _fail(
            "missing required environment variable(s): "
            + ", ".join(missing)
            + ". Set them (e.g. in a .env file) and try again."
        )

    try:
        state = asyncio.run(run_pipeline(idea, settings=settings))
    except BudgetExceededError as exc:
        _fail(
            f"{exc} No forecast jobs were submitted; lower the market/primitive count "
            f"or raise the credit ceiling."
        )
    except InsufficientCreditsError as exc:
        link = f" Top up at: {exc.top_up_url}" if exc.top_up_url else ""
        _fail(f"insufficient Sybilion credits — {exc}.{link}")
    except ConfigError as exc:
        _fail(str(exc))
        return  # pragma: no cover - _fail always raises

    written = _write_reports(state, out_dir, fmt)

    report_json = state.report_json or {}
    markets = _ranked_markets(report_json, max_markets)

    if markets:
        console.print(_render_ranking_table(markets))
    else:
        console.print("[yellow]No markets were ranked for this idea.[/yellow]")

    if state.dropped_series:
        console.print(
            f"[dim]{len(state.dropped_series)} series dropped before forecasting "
            f"(see report flags).[/dim]"
        )

    console.print(f"\n[bold yellow]⚠ {V1_LIMITATION_NOTE}[/bold yellow]")

    if written:
        paths = ", ".join(str(p) for p in written)
        console.print(f"[green]Wrote report(s):[/green] {paths}")
    else:
        console.print("[yellow]No report artifacts were written.[/yellow]")


@app.command()
def config() -> None:
    """Print the active (redacted) provider/model/source + creds-present + hints.

    Shows, at a glance, exactly what a ``run`` would use — the decompose provider
    and its active model, the demand source, and a present/absent flag for each
    credential — so an opaque failure (e.g. empty Apify baskets) is diagnosable
    without guessing. Never prints any secret value, only its presence.

    Any actionable :func:`demand_compass.observability.config_hints` (e.g. the
    flaky free-tier Apify source being active while DataForSEO creds sit unused)
    are highlighted below the table.
    """
    settings = get_settings()
    effective = observability.effective_config(settings)

    table = Table(title="Effective configuration (redacted)")
    table.add_column("Setting", style="bold")
    table.add_column("Value")
    for key, value in effective.items():
        is_cred = key.startswith("creds.")
        if is_cred:
            value_cell = (
                f"[green]{value}[/green]" if value in {"true", "yes"} else f"[red]{value}[/red]"
            )
        else:
            value_cell = f"[cyan]{value}[/cyan]"
        table.add_row(key, value_cell)
    console.print(table)

    hints = observability.config_hints(settings)
    if hints:
        console.print("\n[bold yellow]Hints:[/bold yellow]")
        for hint in hints:
            console.print(f"  [yellow]•[/yellow] {hint}")
    else:
        console.print("\n[green]No configuration issues detected.[/green]")


@app.command("auth-check")
def auth_check() -> None:
    """Check Sybilion credentials and print user id, tier, and balance (EUR)."""
    settings = get_settings()
    if not settings.sybilion_api_key:
        _fail("missing required environment variable: SYBILION_API_KEY.")

    async def _run() -> dict[str, Any]:
        async with SybilionClient(
            api_key=settings.sybilion_api_key,
            base_url=settings.sybilion_base_url,
        ) as client:
            return await client.whoami()

    try:
        me = asyncio.run(_run())
    except InsufficientCreditsError as exc:
        link = f" Top up at: {exc.top_up_url}" if exc.top_up_url else ""
        _fail(f"insufficient Sybilion credits — {exc}.{link}")
    except ConfigError as exc:
        _fail(str(exc))
        return  # pragma: no cover - _fail always raises
    except Exception as exc:  # noqa: BLE001 - surface any client/network failure cleanly
        _fail(f"Sybilion auth check failed: {exc}")
        return  # pragma: no cover - _fail always raises

    user_id = me.get("user_id", "?")
    tier = me.get("api_usage_tier", "?")
    balance_cents = me.get("balance_eur_cents")
    available_cents = me.get("available_eur_cents")

    table = Table(title="Sybilion account")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("user_id", str(user_id))
    table.add_row("tier", str(tier))
    if isinstance(balance_cents, (int, float)):
        table.add_row("balance", f"€{float(balance_cents) / 100:.2f}")
    else:
        table.add_row("balance", "—")
    if isinstance(available_cents, (int, float)):
        table.add_row("available", f"€{float(available_cents) / 100:.2f}")
    console.print(table)


@app.command()
def catalog() -> None:
    """Fetch the live Sybilion catalog and print regions, categories, and mismatches."""
    settings = get_settings()
    if not settings.sybilion_api_key:
        _fail("missing required environment variable: SYBILION_API_KEY.")

    cache = DiskCache(settings.cache_dir)

    async def _run() -> Any:
        async with SybilionClient(
            api_key=settings.sybilion_api_key,
            base_url=settings.sybilion_base_url,
        ) as client:
            return await fetch_catalog(client, cache=cache)

    try:
        cat = asyncio.run(_run())
    except ConfigError as exc:
        _fail(str(exc))
        return  # pragma: no cover - _fail always raises
    except Exception as exc:  # noqa: BLE001 - surface any client/network failure cleanly
        _fail(f"catalog fetch failed: {exc}")
        return  # pragma: no cover - _fail always raises

    regions_table = Table(title="Regions")
    regions_table.add_column("Code", justify="right", style="bold")
    regions_table.add_column("Name")
    for code in sorted(cat.regions):
        regions_table.add_row(str(code), str(cat.regions[code]))
    console.print(regions_table)

    categories_table = Table(title="Driver categories")
    categories_table.add_column("Code", justify="right", style="bold")
    categories_table.add_column("Name")
    for code in sorted(cat.categories):
        categories_table.add_row(str(code), str(cat.categories[code]))
    console.print(categories_table)

    mismatches = check_catalog_against_appendix(cat)
    if mismatches:
        console.print("\n[bold yellow]Appendix mismatches:[/bold yellow]")
        for warning in mismatches:
            console.print(f"  [yellow]•[/yellow] {warning}")
    else:
        console.print("\n[green]Catalog matches Appendix A/B.[/green]")


@app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        "-h",
        help="Interface to bind the web server to.",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        "-p",
        help="TCP port to listen on.",
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable uvicorn auto-reload (development).",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Emit the full INFO stage-by-stage trace from the pipeline "
        "(without it, only WARNING+ failures are shown).",
    ),
) -> None:
    """Serve the FastAPI web app (UI + API) under uvicorn for local development.

    Runs ``demand_compass.web.api:app`` — the same ASGI app that the AWS Lambda
    wraps with Mangum — so local dev gets true SSE streaming on ``/api/run/stream``.

    Args:
        host: Interface to bind to (default ``127.0.0.1``).
        port: TCP port to listen on (default ``8000``).
        reload: Whether to enable uvicorn's auto-reload for development.
        verbose: When ``True``, configure ``demand_compass`` logging at ``INFO``
            so each pipeline run served over HTTP emits its full stage trace.
    """
    import uvicorn

    observability.configure_logging(verbose=verbose)

    uvicorn.run("demand_compass.web.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":  # pragma: no cover
    app()
