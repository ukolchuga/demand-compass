"""On-disk JSON cache (SPEC §6/§12 — reproducible runs, metered Apify pulls).

A tiny, dependency-free cache that persists JSON-serialisable values under
``cache_dir/<namespace>/<key>.json``. Reads tolerate missing or corrupt files
(returning ``None``) so a cold cache never breaks a run, and writes create their
parent directories lazily.

Namespaces used elsewhere in the pipeline: ``"trends"``, ``"catalog"``,
``"decompose"``, ``"forecast_artifact"``. Cache keys are sha256 hex digests so
they are filesystem-safe and stable across processes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    """A namespaced JSON cache backed by files under ``cache_dir``.

    Each entry lives at ``cache_dir/<namespace>/<key>.json``. The cache is
    deliberately forgiving on read: any missing, unreadable, or malformed file
    yields ``None`` rather than raising, so a partially-populated or corrupt
    cache degrades to a fresh fetch instead of a hard failure.
    """

    def __init__(self, cache_dir: Path) -> None:
        """Bind the cache to ``cache_dir`` (created lazily on first write)."""
        self.cache_dir = Path(cache_dir)

    def _path(self, namespace: str, key: str) -> Path:
        """Resolve the on-disk path for ``namespace``/``key``."""
        return self.cache_dir / namespace / f"{key}.json"

    def get_json(self, namespace: str, key: str) -> Any | None:
        """Return the cached value, or ``None`` if missing or unreadable.

        Any read or decode error (no file, permission denied, invalid JSON) is
        swallowed and reported as a miss so a damaged cache cannot break a run.
        """
        path = self._path(namespace, key)
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def set_json(self, namespace: str, key: str, value: Any) -> None:
        """Write ``value`` as JSON to ``cache_dir/namespace/<key>.json``.

        Parent directories are created lazily. JSON is dumped with
        ``ensure_ascii=False`` (so non-ASCII keywords stay readable) and
        ``indent=2`` for human-inspectable cache files.
        """
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, indent=2)

    @staticmethod
    def make_key(*parts: object) -> str:
        """Return the sha256 hex digest of ``"|".join(map(str, parts))``.

        Stable across processes and filesystem-safe, so callers can build
        cache keys from arbitrary tuples of fields.
        """
        raw = "|".join(map(str, parts))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def trends_cache_key(keyword: str, geo: str, timeframe: str) -> str:
    """Cache key for one Google-Trends keyword pull (keyword lowercased)."""
    return DiskCache.make_key("trends", keyword.lower(), geo, timeframe)


def decompose_cache_key(raw_text: str, model: str) -> str:
    """Cache key for an idea decomposition, keyed by raw text + model.

    Keying on ``(raw_text, model)`` makes decomposition reproducible: the same
    idea run against the same model reuses the cached decomposition.
    """
    return DiskCache.make_key("decompose", raw_text, model)
