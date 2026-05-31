"""Tests for the on-disk JSON cache (SPEC §6) — DiskCache + key helpers.

Focus: round-trip set/get, make_key stability & format, missing/corrupt-key
None, lazy dir creation, JSON dump options (ensure_ascii=False, indent=2),
and the trends_cache_key / decompose_cache_key derived keys.
"""

from __future__ import annotations

import hashlib

from demand_compass.cache import (
    DiskCache,
    decompose_cache_key,
    trends_cache_key,
)

# --------------------------------------------------------------------------- #
# make_key                                                                    #
# --------------------------------------------------------------------------- #


def test_make_key_is_sha256_of_pipe_joined_parts():
    expected = hashlib.sha256(b"trends|yoga|DE").hexdigest()
    assert DiskCache.make_key("trends", "yoga", "DE") == expected


def test_make_key_stable_across_calls():
    a = DiskCache.make_key("a", 1, "b", 2.5)
    b = DiskCache.make_key("a", 1, "b", 2.5)
    assert a == b
    assert len(a) == 64  # sha256 hex


def test_make_key_coerces_non_strings_via_str():
    assert DiskCache.make_key(1, 2) == DiskCache.make_key("1", "2")
    assert DiskCache.make_key(True) == DiskCache.make_key("True")


def test_make_key_order_sensitive():
    assert DiskCache.make_key("a", "b") != DiskCache.make_key("b", "a")


def test_make_key_separator_disambiguates():
    # "a" + "bc"  vs  "ab" + "c"  must differ thanks to the "|" separator
    assert DiskCache.make_key("a", "bc") != DiskCache.make_key("ab", "c")


# --------------------------------------------------------------------------- #
# round-trip                                                                  #
# --------------------------------------------------------------------------- #


def test_set_get_round_trip(tmp_path):
    cache = DiskCache(tmp_path)
    value = {"hello": "world", "n": 3, "list": [1, 2, 3], "nested": {"k": 1.5}}
    cache.set_json("trends", "k1", value)
    assert cache.get_json("trends", "k1") == value


def test_get_missing_key_returns_none(tmp_path):
    cache = DiskCache(tmp_path)
    assert cache.get_json("trends", "does-not-exist") is None


def test_get_missing_namespace_returns_none(tmp_path):
    cache = DiskCache(tmp_path)
    assert cache.get_json("never-written", "k") is None


def test_corrupt_json_returns_none(tmp_path):
    cache = DiskCache(tmp_path)
    path = tmp_path / "trends" / "bad.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ this is not valid json ", encoding="utf-8")
    assert cache.get_json("trends", "bad") is None


def test_set_creates_dirs_lazily(tmp_path):
    nested = tmp_path / "deep" / "tree"
    cache = DiskCache(nested)
    assert not nested.exists()
    cache.set_json("catalog", "v1", {"a": 1})
    assert (nested / "catalog" / "v1.json").exists()
    assert cache.get_json("catalog", "v1") == {"a": 1}


def test_set_overwrites_existing(tmp_path):
    cache = DiskCache(tmp_path)
    cache.set_json("decompose", "k", {"v": 1})
    cache.set_json("decompose", "k", {"v": 2})
    assert cache.get_json("decompose", "k") == {"v": 2}


def test_write_path_layout(tmp_path):
    cache = DiskCache(tmp_path)
    cache.set_json("forecast_artifact", "abc", {"ok": True})
    assert (tmp_path / "forecast_artifact" / "abc.json").is_file()


def test_json_dump_options(tmp_path):
    cache = DiskCache(tmp_path)
    cache.set_json("trends", "k", {"kw": "Café Ölü", "n": 1})
    raw = (tmp_path / "trends" / "k.json").read_text(encoding="utf-8")
    # ensure_ascii=False -> non-ASCII written literally, not \u-escaped
    assert "Café Ölü" in raw
    assert "\\u" not in raw
    # indent=2 -> pretty-printed (contains newlines + 2-space indent)
    assert "\n" in raw
    assert '\n  "' in raw


def test_namespaces_are_isolated(tmp_path):
    cache = DiskCache(tmp_path)
    cache.set_json("trends", "k", {"src": "trends"})
    cache.set_json("decompose", "k", {"src": "decompose"})
    assert cache.get_json("trends", "k") == {"src": "trends"}
    assert cache.get_json("decompose", "k") == {"src": "decompose"}


def test_get_json_preserves_unicode_round_trip(tmp_path):
    cache = DiskCache(tmp_path)
    value = {"2021-01-01": 12.5, "keyword": "ärger müde"}
    cache.set_json("trends", "u", value)
    assert cache.get_json("trends", "u") == value


# --------------------------------------------------------------------------- #
# derived keys                                                                #
# --------------------------------------------------------------------------- #


def test_trends_cache_key_lowercases_keyword_only():
    expected = DiskCache.make_key("trends", "yoga app", "DE", "2004-present")
    assert trends_cache_key("Yoga App", "DE", "2004-present") == expected


def test_trends_cache_key_geo_and_timeframe_not_lowercased():
    upper = trends_cache_key("yoga", "DE", "2004-present")
    lower = trends_cache_key("yoga", "de", "2004-present")
    assert upper != lower  # geo case is significant


def test_trends_cache_key_stable():
    a = trends_cache_key("Meditation", "US", "2004-present")
    b = trends_cache_key("meditation", "US", "2004-present")
    assert a == b  # keyword case-folded
    assert len(a) == 64


def test_decompose_cache_key_depends_on_text_and_model():
    base = decompose_cache_key("an idea", "claude-sonnet-4-6")
    assert base == decompose_cache_key("an idea", "claude-sonnet-4-6")
    assert base != decompose_cache_key("an idea", "claude-haiku")
    assert base != decompose_cache_key("another idea", "claude-sonnet-4-6")


def test_decompose_cache_key_matches_make_key():
    assert decompose_cache_key("idea", "m") == DiskCache.make_key("decompose", "idea", "m")
    assert len(decompose_cache_key("idea", "m")) == 64
