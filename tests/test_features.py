"""Leakage tests for the pre-fight features (src/features.py).

The two that matter most:
  * test_deleting_later_fights_changes_nothing - for a sample of bouts, rebuild every
    feature using only the fights up to that bout and check the result is identical;
  * test_a_bouts_own_result_and_stats_are_never_used - scramble a bout's own result
    and stats; its features must not move (and later bouts' features must).
"""
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED
from src.features import FEATURES, RATES, build, load_inputs

pytestmark = pytest.mark.skipif(not (PROCESSED / "elo_params.json").exists(),
                                reason="run `python -m src.clean` and `python -m src.elo` first")


@pytest.fixture(scope="module")
def data():
    fights, stats, fighters, params = load_inputs()
    F, mt = build(fights, stats, fighters, params)
    return {"fights": fights, "stats": stats, "fighters": fighters, "params": params, "F": F, "mt": mt}


def _rows(F, fight_id):
    return F[F.fight_id == fight_id].set_index("corner").sort_index()[FEATURES]


def _sample_bouts(fights, n, seed):
    pool = fights[(fights.date >= "2001-01-01") & fights.has_stats]
    return pool.sample(n, random_state=seed)


def test_deleting_later_fights_changes_nothing(data):
    fights = data["fights"]
    for _, t in _sample_bouts(fights, 15, seed=7).iterrows():
        keep = (fights.date < t.date) | ((fights.date == t.date) & (fights.bout_seq <= t.bout_seq))
        kept = fights[keep]
        F_cut, _ = build(kept, data["stats"][data["stats"].fight_id.isin(kept.fight_id)],
                         data["fighters"], data["params"])
        pd.testing.assert_frame_equal(_rows(F_cut, t.fight_id), _rows(data["F"], t.fight_id),
                                      check_exact=True, obj=f"bout {t.fight_id} on {t.date.date()}")


@pytest.mark.parametrize("cutoff", ["2006-01-01", "2015-06-01", "2023-01-01"])
def test_whole_table_identical_before_cutoff(data, cutoff):
    fights = data["fights"]
    kept = fights[fights.date < cutoff]
    F_cut, mt_cut = build(kept, data["stats"], data["fighters"], data["params"])
    full = data["F"][data["F"].fight_id.isin(kept.fight_id)].reset_index(drop=True)
    pd.testing.assert_frame_equal(F_cut.reset_index(drop=True), full, check_exact=True)
    full_mt = data["mt"][data["mt"].fight_id.isin(kept.fight_id)].reset_index(drop=True)
    pd.testing.assert_frame_equal(mt_cut.reset_index(drop=True), full_mt, check_exact=True)


def test_a_bouts_own_result_and_stats_are_never_used(data):
    """Scramble ONE bout at a time (scrambling several at once would let an earlier
    scrambled bout legitimately change a later one's Elo through shared opponents)."""
    targets = _sample_bouts(data["fights"][data["fights"].result.isin(["red", "blue"])], 8, seed=11)
    num = data["stats"].select_dtypes("number").columns
    for _, t in targets.iterrows():
        fights, stats = data["fights"].copy(), data["stats"].copy()
        m = fights.fight_id == t.fight_id
        fights.loc[m, "result"] = fights.loc[m, "result"].map({"red": "blue", "blue": "red"})  # flip the winner
        fights.loc[m, "method"] = "Submission"
        fights.loc[m, "fight_seconds"] = 61.0
        sm = stats.fight_id == t.fight_id
        stats.loc[sm, num] = stats.loc[sm, num] * 7 + 3                                    # inflate every stat
        F_bad, _ = build(fights, stats, data["fighters"], data["params"])
        pd.testing.assert_frame_equal(_rows(F_bad, t.fight_id), _rows(data["F"], t.fight_id),
                                      check_exact=True, obj=f"bout {t.fight_id}")
        # ... while the scrambled bout DOES change these fighters' later features (the test has teeth)
        later = data["F"][data["F"].fighter_id.isin([t.red_id, t.blue_id]) & (data["F"].date > t.date)]
        if len(later):
            a = later.set_index(["fight_id", "corner"])[FEATURES]
            b = F_bad.set_index(["fight_id", "corner"]).loc[a.index, FEATURES]
            assert not a.equals(b)


def test_corner_swap_is_exact_mirror(data):
    mt = data["mt"]
    red = mt[mt.a_corner == "red"].set_index("fight_id")
    blue = mt[mt.a_corner == "blue"].set_index("fight_id").loc[red.index]
    for f in FEATURES:
        np.testing.assert_array_equal(red[f"a_{f}"].values, blue[f"b_{f}"].values)
        np.testing.assert_array_equal(red[f"d_{f}"].values, -blue[f"d_{f}"].values)
    has = red.a_won.notna()
    np.testing.assert_array_equal(red.a_won[has].values, 1 - blue.a_won[has].values)
    mirror = {"a_ko": "b_ko", "a_sub": "b_sub", "a_dec": "b_dec", "b_dec": "a_dec", "b_sub": "a_sub", "b_ko": "a_ko"}
    assert (red.method6.map(mirror).fillna("-") == blue.method6.fillna("-")).all()
    # each bout appears exactly twice, and the label is balanced
    assert mt.groupby("fight_id").size().eq(2).all()
    assert mt.a_won.mean() == pytest.approx(0.5)


def test_career_rates_match_a_direct_calculation(data):
    """Recompute one long-career fighter's numbers straight from the stats table."""
    F, fights, stats = data["F"], data["fights"], data["stats"]
    fid = stats.fighter_id.value_counts().index[0]
    mine = F[F.fighter_id == fid].iloc[-1]                     # profile before his latest bout
    earlier = fights[(fights.date < mine.date) & ((fights.red_id == fid) | (fights.blue_id == fid))]
    s = stats[stats.fight_id.isin(earlier.fight_id)]
    own, opp = s[s.fighter_id == fid], s[s.fighter_id != fid]
    minutes = earlier.set_index("fight_id").loc[own.fight_id, "fight_seconds"].sum() / 60
    assert mine.n_fights == len(earlier)
    assert mine.slpm_car == pytest.approx(own.sig_landed.sum() / minutes)
    assert mine.sapm_car == pytest.approx(opp.sig_landed.sum() / minutes)
    assert mine.str_acc_car == pytest.approx(own.sig_landed.sum() / own.sig_att.sum())
    assert mine.td_def_car == pytest.approx(1 - opp.td_landed.sum() / opp.td_att.sum())
    assert mine.td15_car == pytest.approx(15 * own.td_landed.sum() / minutes)
    last3 = earlier.sort_values(["date", "bout_seq"]).fight_id.iloc[-3:]
    o3 = own[own.fight_id.isin(last3)]
    m3 = earlier.set_index("fight_id").loc[o3.fight_id, "fight_seconds"].sum() / 60
    assert mine.slpm_l3 == pytest.approx(o3.sig_landed.sum() / m3)
    wins = (earlier.winner_id == fid).sum()
    ko = ((earlier.winner_id == fid) & (earlier.method == "KO/TKO")).sum()
    assert mine.wins == wins and mine.ko_win_share == pytest.approx(ko / wins)


def test_missing_profile_data_is_invisible_to_the_model(data):
    """A blank reach/height/DOB predicts losing (it means the fighter was cut soon after),
    so gaps must be filled with ordinary-looking values and never flagged to the model."""
    F = data["F"]
    for c in ["age", "height_in", "reach_in", "southpaw", "switch"]:
        assert F[c].notna().all(), c
    assert (F.reach_in % 1 == 0).all() and (F.height_in % 1 == 0).all()   # imputed values look like real ones
    assert "profile_imputed" not in FEATURES
    assert not any("imputed" in c for c in data["mt"].columns)


def test_debut_rows_have_no_history(data):
    deb = data["F"][data["F"].n_fights == 0]
    assert (deb.debut == 1).all() and (deb.elo == data["params"].initial).all()
    assert (deb.win_streak == 0).all() and deb.days_since_last.isna().all()
    for w in ["car", "l3", "l5", "ewm"]:
        assert deb[[f"{r}_{w}" for r in RATES]].isna().all().all()
