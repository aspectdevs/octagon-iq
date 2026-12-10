"""Tests for odds handling (src/odds.py) and the evaluation helpers (src/evaluate.py)."""
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED, TEST_START
from src.evaluate import boot_ci, calibration_table, paired, six_market
from src.odds import implied_prob, match_to_fights, name_key, name_sim, no_vig


# ---------------------------------------------------------------- odds maths
def test_implied_prob_american_odds():
    np.testing.assert_allclose(implied_prob([-150, 130, 100, -100]), [0.6, 100 / 230, 0.5, 0.5])


def test_no_vig_removes_margin_and_sums_to_one():
    p, over = no_vig([-150], [130])
    assert p[0] == pytest.approx(0.6 / (0.6 + 100 / 230))
    assert over[0] == pytest.approx(0.6 + 100 / 230 - 1)          # ~3.5% bookmaker margin
    p, over = no_vig([-110], [-110])                               # a pick'em line
    assert p[0] == pytest.approx(0.5) and over[0] == pytest.approx(2 * 110 / 210 - 1)
    p_r, _ = no_vig([250], [-300]); p_b, _ = no_vig([-300], [250])
    assert p_r[0] + p_b[0] == pytest.approx(1.0)                  # swapping sides swaps the probability


def test_six_market_normalises_props():
    m = pd.DataFrame({"odds_red_ko": [200], "odds_red_sub": [400], "odds_red_dec": [150],
                      "odds_blue_dec": [300], "odds_blue_sub": [900], "odds_blue_ko": [350]})
    out = six_market(m)
    assert out.sum(axis=1).iloc[0] == pytest.approx(1.0)
    assert out.red_dec.iloc[0] > out.blue_sub.iloc[0]


# ---------------------------------------------------------------- name matching
def test_name_key_and_similarity():
    assert name_key("  José Aldo Jr. ") == "jose aldo jr"
    assert name_key("Ashlee Evans-Smith") == "ashlee evans smith"
    assert name_sim("dong hyun kim", "kim dong hyun") == 1.0
    assert name_sim("jon jones", "jon jonse") > 0.8
    assert name_sim("jon jones", "daniel cormier") < 0.5


def _toy():
    fights = pd.DataFrame({
        "fight_id": ["f1", "f2", "f3"],
        "date": pd.to_datetime(["2025-03-01", "2025-03-01", "2025-04-05"]),
        "red_id": ["A", "C", "E"], "blue_id": ["B", "D", "F"],
        "red_name": ["Alex Pereira", "King Green", "Tom Aspinall"],
        "blue_name": ["Jiri Prochazka", "Paddy Pimblett", "Curtis Blaydes"]})
    fighters = pd.DataFrame({"fighter_id": list("ABCDEF"),
                             "name": ["Alex Pereira", "Jiri Prochazka", "King Green", "Paddy Pimblett",
                                      "Tom Aspinall", "Curtis Blaydes"],
                             "alt_name": [None] * 6})
    odds = pd.DataFrame({
        "date": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-06-01"]),
        # row 0: corners the other way round; row 1: renamed fighter, one day off (time zones);
        # row 2: a date with no UFC event -> must stay unmatched
        "R_fighter": ["Jiri Prochazka", "Bobby Green", "Tom Aspinall"],
        "B_fighter": ["Alex Pereira", "Paddy Pimblett", "Curtis Blaydes"],
        "R_odds": [200, 150, -400], "B_odds": [-250, -180, 300], "Winner": ["Blue", "Blue", "Red"]})
    for m in ("ko", "sub", "dec"):
        odds[f"r_{m}_odds"], odds[f"b_{m}_odds"] = 300, 500
    return fights, fighters, odds


def test_match_flips_corners_to_face_our_red():
    fights, fighters, odds = _toy()
    matched, unmatched = match_to_fights(odds, fights, fighters)
    m = matched.set_index("fight_id")
    assert m.loc["f1", "swapped"]
    assert m.loc["f1", "odds_red"] == -250 and m.loc["f1", "odds_blue"] == 200   # Pereira's price stays with Pereira
    assert m.loc["f1", "odds_winner"] == "red"                                   # 'Blue' in their file = our red


def test_match_handles_renames_and_rejects_wrong_dates():
    fights, fighters, odds = _toy()
    matched, unmatched = match_to_fights(odds, fights, fighters)
    assert set(matched.fight_id) == {"f1", "f2"}
    assert list(unmatched.R_fighter) == ["Tom Aspinall"]          # right names, wrong date: not matched


# ---------------------------------------------------------------- evaluation helpers
def test_boot_ci_and_paired():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 1.0, 5000)
    lo, hi = boot_ci(v, rng, n_boot=500)
    assert lo < v.mean() < hi and hi - lo < 0.1
    d = paired(np.full(100, 0.6), np.full(100, 0.7), rng)
    assert d["diff"] == pytest.approx(-0.1) and d["lo"] == pytest.approx(-0.1)


def test_calibration_table_has_ten_equal_groups():
    rng = np.random.default_rng(1)
    p = rng.random(1000); y = (rng.random(1000) < p).astype(float)
    cal = calibration_table(p, y)
    assert len(cal) == 10 and (cal.n == 100).all()
    assert (cal.pred.diff().dropna() > 0).all()


@pytest.mark.skipif(not (PROCESSED / "test_predictions.parquet").exists(), reason="run `python -m src.evaluate` first")
def test_test_predictions_are_test_years_only():
    p = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    assert (p.date >= pd.Timestamp(TEST_START)).all()
    assert p.p_red.between(0, 1, inclusive="neither").all()
    six = p[["red_ko", "red_sub", "red_dec", "blue_dec", "blue_sub", "blue_ko"]].sum(axis=1)
    np.testing.assert_allclose(six, 1.0, atol=1e-9)
