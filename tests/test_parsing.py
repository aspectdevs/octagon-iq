"""Unit tests for every text -> number/category conversion in src/clean.py."""
import math

import numpy as np
import pandas as pd
import pytest

from src.clean import (fight_seconds, method_group, norm_name, parse_dob, parse_height, parse_mmss,
                       parse_of, parse_outcome, parse_reach, parse_weight, parse_weight_class,
                       round_lengths, scheduled_rounds, score_candidate, url_id)


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def test_parse_of():
    assert parse_of("45 of 98") == (45, 98)
    assert parse_of("0 of 0") == (0, 0)
    assert all(isnan(v) for v in parse_of("---"))
    assert all(isnan(v) for v in parse_of(np.nan))
    with pytest.raises(ValueError):
        parse_of("45/98")


def test_parse_mmss():
    assert parse_mmss("3:21") == 201
    assert parse_mmss("0:00") == 0
    assert parse_mmss("10:05") == 605
    assert isnan(parse_mmss("--"))
    with pytest.raises(ValueError):
        parse_mmss("3m21s")


def test_parse_height_reach_weight():
    assert parse_height("5' 11\"") == 71
    assert parse_height("6' 0\"") == 72
    assert isnan(parse_height("--"))
    assert parse_reach('66"') == 66
    assert parse_reach('72.5"') == 72.5
    assert isnan(parse_reach("--"))
    assert parse_weight("155 lbs.") == 155
    assert isnan(parse_weight("--"))


def test_parse_dob():
    assert parse_dob("Feb 01, 1994") == pd.Timestamp("1994-02-01")
    assert parse_dob("--") is pd.NaT


def test_parse_outcome():
    assert parse_outcome("W/L") == "red"
    assert parse_outcome("L/W") == "blue"
    assert parse_outcome("D/D") == "draw"
    assert parse_outcome("NC/NC") == "nc"


def test_method_group_strips_trailing_spaces():
    assert method_group("KO/TKO ") == "KO/TKO"
    assert method_group("TKO - Doctor's Stoppage") == "KO/TKO"
    assert method_group("Submission ") == "Submission"
    assert method_group("Decision - Split ") == "Decision"
    assert method_group("DQ") == "DQ"
    assert method_group("Overturned ") == "Overturned"
    assert method_group("Could Not Continue ") == "Other"


@pytest.mark.parametrize("raw,division,title,gender", [
    ("Lightweight Bout", "Lightweight", False, "M"),
    ("UFC Light Heavyweight Title Bout", "Light Heavyweight", True, "M"),
    ("Heavyweight Bout", "Heavyweight", False, "M"),
    ("UFC Women's Strawweight Title Bout", "Women's Strawweight", True, "F"),
    ("Women's Flyweight Bout", "Women's Flyweight", False, "F"),
    ("UFC Interim Bantamweight Title Bout", "Bantamweight", True, "M"),
    ("Catch Weight Bout", "Catch Weight", False, "M"),
    ("UFC Superfight Championship Bout", "Open Weight", True, "M"),
    ("UFC 2 Tournament Title Bout", "Open Weight", False, "M"),
    ("Ultimate Fighter 32 Middleweight Tournament Title Bout", "Middleweight", False, "M"),
    ("Road to UFC 3 Women's Strawweight Tournament TitleBout", "Women's Strawweight", False, "F"),
])
def test_parse_weight_class(raw, division, title, gender):
    out = parse_weight_class(raw)
    assert (out["division"], out["is_title"], out["gender"]) == (division, title, gender)


def test_rounds_and_fight_time():
    assert round_lengths("3 Rnd (5-5-5)") == [5, 5, 5]
    assert round_lengths("1 Rnd + OT (12-3)") == [12, 3]
    assert round_lengths("No Time Limit") is None
    assert scheduled_rounds("5 Rnd (5-5-5-5-5)") == 5
    assert scheduled_rounds("1 Rnd + 2OT (15-3-3)") == 1
    assert isnan(scheduled_rounds("No Time Limit"))
    # finished 4:58 into round 2 of a 5-round fight -> 5 min + 4:58
    assert fight_seconds(2, 298, [5, 5, 5, 5, 5]) == 598
    # 3-round decision -> 15 min
    assert fight_seconds(3, 300, [5, 5, 5]) == 900
    # overtime round after a 12-minute first round
    assert fight_seconds(2, 60, [12, 3]) == 780
    assert fight_seconds(1, 100, None) == 100


def test_ids_and_names():
    assert url_id("http://ufcstats.com/fighter-details/93fe7332d16c6ad9") == "93fe7332d16c6ad9"
    assert url_id("http://ufcstats.com/fight-details/7de3df8199eafe71 ") == "7de3df8199eafe71"
    assert norm_name("  Jon   Jones ") == "Jon Jones"


def test_duplicate_name_scoring():
    d = pd.Timestamp("2024-07-13")
    # 145-lb fighter aged 27 vs 160-lb fighter aged 46, in a lightweight (155) bout:
    young = score_candidate(145, pd.Timestamp("1996-12-27"), d, "Lightweight")
    old = score_candidate(160, pd.Timestamp("1977-10-08"), d, "Lightweight")
    assert young < old
    # weight decides when ages are normal
    assert score_candidate(125, pd.NaT, d, "Flyweight") < score_candidate(185, pd.NaT, d, "Flyweight")
    # women's divisions use the same limits
    assert score_candidate(115, pd.NaT, d, "Women's Strawweight") == 0
    # under 18 is impossible
    assert score_candidate(155, pd.Timestamp("2010-01-01"), d, "Lightweight") >= 1000


def test_unlisted_fighter_bouts():
    """A debut the fighter list doesn't have yet is left out for now; an old unknown name is an error."""
    import pandas as pd
    import pytest
    from src.clean import unlisted_bouts, NEW_FIGHTER_GRACE_DAYS
    assert (pd.Timestamp("2026-12-06") - pd.Timestamp("2026-10-01")).days > NEW_FIGHTER_GRACE_DAYS
    newest = pd.Timestamp("2026-12-06")
    assert unlisted_bouts([], newest) == set()
    assert unlisted_bouts([("New Guy", "f1", pd.Timestamp("2026-12-06"))], newest) == {"f1"}
    old = pd.Timestamp("2026-10-01")                                  # more than NEW_FIGHTER_GRACE_DAYS before
    with pytest.raises(ValueError, match="Old Typo"):
        unlisted_bouts([("New Guy", "f1", newest), ("Old Typo", "f2", old)], newest)
