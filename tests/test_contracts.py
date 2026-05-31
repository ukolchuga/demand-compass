"""Tests for the core data contracts (SPEC §7) — validators on the frozen models.

Focus: weight normalization (IdeaDecomposition), driver-code range/dedupe
(CategoryPrimitive), seed-keyword cleaning, and the DemandSeries observation
validator (>=60 points, gapless, chronological, finite, de-duplicated).
"""

from __future__ import annotations

import math
from datetime import date

import pytest
from pydantic import ValidationError

from demand_compass.contracts import (
    CategoryPrimitive,
    DemandSeries,
    IdeaDecomposition,
    Market,
    make_idea_id,
    month_key,
    months_between,
    next_month,
    parse_month_key,
)

# --------------------------------------------------------------------------- #
# Helpers / fixtures                                                          #
# --------------------------------------------------------------------------- #


def _gapless_series(n: int, *, start: date = date(2010, 1, 1)) -> dict[str, float]:
    """Build a gapless monthly series of ``n`` first-of-month keys -> float."""
    out: dict[str, float] = {}
    d = start
    for i in range(n):
        out[month_key(d)] = float(i)
        d = next_month(d)
    return out


def _primitive(weight: float, *, pid: str = "p", codes: list[int] | None = None) -> CategoryPrimitive:
    return CategoryPrimitive(
        id=pid,
        label=pid.upper(),
        weight=weight,
        seed_keywords=["alpha", "beta", "gamma"],
        sybilion_driver_categories=codes if codes is not None else [9, 10],
    )


# --------------------------------------------------------------------------- #
# Month / date helpers                                                        #
# --------------------------------------------------------------------------- #


def test_parse_month_key_roundtrip():
    d = parse_month_key("2021-07-01")
    assert d == date(2021, 7, 1)
    assert month_key(d) == "2021-07-01"


def test_parse_month_key_rejects_non_first_of_month():
    with pytest.raises(ValueError):
        parse_month_key("2021-07-15")


def test_month_key_forces_first_of_month():
    assert month_key(date(2021, 7, 15)) == "2021-07-01"


def test_next_month_wraps_year():
    assert next_month(date(2021, 12, 1)) == date(2022, 1, 1)
    assert next_month(date(2021, 1, 1)) == date(2021, 2, 1)


def test_months_between_signed():
    assert months_between(date(2020, 1, 1), date(2021, 1, 1)) == 12
    assert months_between(date(2021, 1, 1), date(2020, 1, 1)) == -12
    assert months_between(date(2020, 1, 1), date(2020, 1, 1)) == 0


def test_make_idea_id_deterministic_and_normalized():
    a = make_idea_id("A Cool App Idea")
    b = make_idea_id("  a cool   app idea ")
    assert a == b  # case + whitespace normalized
    assert a.startswith("idea_")
    assert len(a) == len("idea_") + 12
    assert make_idea_id("something else") != a


# --------------------------------------------------------------------------- #
# CategoryPrimitive — driver codes & keywords                                 #
# --------------------------------------------------------------------------- #


def test_driver_codes_dedupe_preserve_order():
    p = _primitive(0.5, codes=[10, 9, 10, 9, 24])
    assert p.sybilion_driver_categories == [10, 9, 24]


def test_driver_codes_reject_below_range():
    with pytest.raises(ValidationError):
        _primitive(0.5, codes=[0, 9])


def test_driver_codes_reject_above_range():
    with pytest.raises(ValidationError):
        _primitive(0.5, codes=[9, 49])


def test_driver_codes_boundaries_accepted():
    p = _primitive(0.5, codes=[1, 48])
    assert p.sybilion_driver_categories == [1, 48]


def test_driver_codes_require_at_least_one():
    with pytest.raises(ValidationError):
        _primitive(0.5, codes=[])


def test_seed_keywords_dedupe_case_insensitive_and_strip():
    p = CategoryPrimitive(
        id="p",
        label="P",
        weight=0.5,
        seed_keywords=["  Yoga ", "yoga", "YOGA", "meditation", "Sleep"],
        sybilion_driver_categories=[9, 10],
    )
    # "yoga" variants collapse to one; survivors keep first-seen casing & strip.
    assert p.seed_keywords == ["Yoga", "meditation", "Sleep"]


def test_seed_keywords_too_few_after_dedupe_raises():
    with pytest.raises(ValidationError):
        CategoryPrimitive(
            id="p",
            label="P",
            weight=0.5,
            seed_keywords=["yoga", "Yoga", "  yoga  "],  # collapse to 1 distinct
            sybilion_driver_categories=[9],
        )


def test_seed_keywords_min_length_enforced_by_field():
    with pytest.raises(ValidationError):
        CategoryPrimitive(
            id="p",
            label="P",
            weight=0.5,
            seed_keywords=["a", "b"],  # only 2 < min_length 3
            sybilion_driver_categories=[9],
        )


def test_seed_keywords_capped_at_20():
    kws = [f"kw{i}" for i in range(30)]
    p = CategoryPrimitive(
        id="p",
        label="P",
        weight=0.5,
        seed_keywords=kws[:20],  # field max_length is 20; pass exactly 20
        sybilion_driver_categories=[9],
    )
    assert len(p.seed_keywords) == 20


def test_primitive_weight_out_of_unit_range_rejected():
    with pytest.raises(ValidationError):
        _primitive(1.5)
    with pytest.raises(ValidationError):
        _primitive(-0.1)


# --------------------------------------------------------------------------- #
# IdeaDecomposition — weight normalization                                    #
# --------------------------------------------------------------------------- #


def test_weights_normalized_to_sum_one():
    dec = IdeaDecomposition(
        idea_id="idea_x",
        raw_text="raw",
        primitives=[_primitive(0.2, pid="a"), _primitive(0.2, pid="b")],
    )
    total = sum(p.weight for p in dec.primitives)
    assert math.isclose(total, 1.0, abs_tol=1e-9)
    # equal inputs -> equal halves
    assert all(math.isclose(p.weight, 0.5, abs_tol=1e-9) for p in dec.primitives)


def test_weights_already_normalized_left_alone():
    dec = IdeaDecomposition(
        idea_id="idea_x",
        raw_text="raw",
        primitives=[_primitive(0.6, pid="a"), _primitive(0.4, pid="b")],
    )
    weights = [p.weight for p in dec.primitives]
    assert math.isclose(weights[0], 0.6, abs_tol=1e-9)
    assert math.isclose(weights[1], 0.4, abs_tol=1e-9)


def test_weights_normalize_preserves_relative_proportions():
    dec = IdeaDecomposition(
        idea_id="idea_x",
        raw_text="raw",
        primitives=[_primitive(0.3, pid="a"), _primitive(0.1, pid="b")],
    )
    weights = [p.weight for p in dec.primitives]
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-9)
    assert math.isclose(weights[0] / weights[1], 3.0, rel_tol=1e-9)


def test_weights_all_zero_raises():
    with pytest.raises(ValidationError):
        IdeaDecomposition(
            idea_id="idea_x",
            raw_text="raw",
            primitives=[_primitive(0.0, pid="a"), _primitive(0.0, pid="b")],
        )


def test_primitives_count_bounds():
    # < 2 primitives rejected
    with pytest.raises(ValidationError):
        IdeaDecomposition(idea_id="i", raw_text="r", primitives=[_primitive(1.0)])
    # > 4 primitives rejected
    with pytest.raises(ValidationError):
        IdeaDecomposition(
            idea_id="i",
            raw_text="r",
            primitives=[_primitive(0.2, pid=f"p{i}") for i in range(5)],
        )


def test_decomposition_four_primitives_ok():
    dec = IdeaDecomposition(
        idea_id="i",
        raw_text="r",
        primitives=[_primitive(0.25, pid=f"p{i}") for i in range(4)],
    )
    assert math.isclose(sum(p.weight for p in dec.primitives), 1.0, abs_tol=1e-9)


# --------------------------------------------------------------------------- #
# Market                                                                      #
# --------------------------------------------------------------------------- #


def test_market_model():
    m = Market(iso_alpha2="DE", sybilion_region_code=276, label="Germany")
    assert m.iso_alpha2 == "DE"
    assert m.sybilion_region_code == 276


# --------------------------------------------------------------------------- #
# DemandSeries — observation validator                                        #
# --------------------------------------------------------------------------- #


def test_demand_series_valid_60_points():
    obs = _gapless_series(60)
    s = DemandSeries(primitive_id="p", market_iso="DE", observations=obs)
    assert s.freq == "monthly"
    assert len(s.observations) == 60
    # default source blend
    assert s.source_blend == {"google_trends": 1.0}
    # keys returned canonicalized & sorted chronologically
    keys = list(s.observations.keys())
    assert keys == sorted(keys)


def test_demand_series_too_short_rejected():
    obs = _gapless_series(59)
    with pytest.raises(ValidationError):
        DemandSeries(primitive_id="p", market_iso="DE", observations=obs)


def test_demand_series_gap_rejected():
    obs = _gapless_series(60)
    keys = sorted(obs)
    # delete a middle month -> creates a gap (still 59, but bump to keep >=60 not trivial;
    # instead build 61 and drop one interior to leave a gap with 60 points)
    obs = _gapless_series(61)
    keys = sorted(obs)
    removed = keys[30]
    del obs[removed]  # now 60 points but one gap
    assert len(obs) == 60
    with pytest.raises(ValidationError):
        DemandSeries(primitive_id="p", market_iso="DE", observations=obs)


def test_demand_series_non_finite_rejected():
    obs = _gapless_series(60)
    first = sorted(obs)[0]
    obs[first] = math.nan
    with pytest.raises(ValidationError):
        DemandSeries(primitive_id="p", market_iso="DE", observations=obs)


def test_demand_series_infinite_rejected():
    obs = _gapless_series(60)
    first = sorted(obs)[0]
    obs[first] = math.inf
    with pytest.raises(ValidationError):
        DemandSeries(primitive_id="p", market_iso="DE", observations=obs)


def test_demand_series_non_first_of_month_key_rejected():
    obs = _gapless_series(60)
    # replace one key with a mid-month date -> parse_month_key raises
    first = sorted(obs)[0]
    val = obs.pop(first)
    obs["2099-06-15"] = val
    with pytest.raises(ValidationError):
        DemandSeries(primitive_id="p", market_iso="DE", observations=obs)


def test_demand_series_keys_are_canonicalized_and_chronological():
    # Build out of order via dict insertion; validator must return sorted canonical keys.
    obs = _gapless_series(60)
    reversed_obs = dict(reversed(list(obs.items())))
    s = DemandSeries(primitive_id="p", market_iso="DE", observations=reversed_obs)
    keys = list(s.observations.keys())
    assert keys == sorted(keys)
    # every key parses as first-of-month
    for k in keys:
        assert parse_month_key(k).day == 1


def test_demand_series_long_gapless_ok():
    # 180 months across many year boundaries stays valid
    obs = _gapless_series(180, start=date(2004, 1, 1))
    s = DemandSeries(primitive_id="p", market_iso="US", observations=obs)
    assert len(s.observations) == 180
