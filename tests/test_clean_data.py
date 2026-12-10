"""Integrity checks on the cleaned tables (run `python -m src.clean` first)."""
import pandas as pd
import pytest

from src.config import PROCESSED

pytestmark = pytest.mark.skipif(not (PROCESSED / "fights.parquet").exists(),
                                reason="run `python -m src.clean` first")


@pytest.fixture(scope="module")
def t():
    return {n: pd.read_parquet(PROCESSED / f"{n}.parquet")
            for n in ["events", "fighters", "fights", "fight_stats", "fight_stats_rounds"]}


def test_keys_unique(t):
    assert t["fights"].fight_id.is_unique
    assert t["fighters"].fighter_id.is_unique
    assert t["events"].event_id.is_unique
    assert not t["fight_stats"].duplicated(["fight_id", "fighter_id"]).any()


def test_every_bout_has_two_known_fighters(t):
    f, ids = t["fights"], set(t["fighters"].fighter_id)
    assert f.red_id.isin(ids).all() and f.blue_id.isin(ids).all()
    assert (f.red_id != f.blue_id).all()
    assert f.date.notna().all()


def test_winner_consistent_with_result(t):
    f = t["fights"]
    assert (f.loc[f.result == "red", "winner_id"] == f.loc[f.result == "red", "red_id"]).all()
    assert (f.loc[f.result == "blue", "winner_id"] == f.loc[f.result == "blue", "blue_id"]).all()
    assert f.loc[f.result.isin(["draw", "nc"]), "winner_id"].isna().all()


def test_stats_are_physically_possible(t):
    s, f = t["fight_stats"], t["fights"]
    for p in ["sig", "total", "td", "head", "body", "leg", "distance", "clinch", "ground"]:
        assert (s[f"{p}_landed"] <= s[f"{p}_att"]).all(), p
    # significant strikes split two ways (by target and by position) must add up
    assert (s.sig_landed == s.head_landed + s.body_landed + s.leg_landed).all()
    assert (s.sig_landed == s.distance_landed + s.clinch_landed + s.ground_landed).all()
    j = s.merge(f[["fight_id", "fight_seconds"]], on="fight_id")
    assert (j.ctrl_s.fillna(0) <= j.fight_seconds + 1).all()


def test_stats_rounds_match_result(t):
    r, f = t["fight_stats_rounds"], t["fights"].set_index("fight_id")
    last = r.groupby("fight_id")["round"].max()
    assert (last == f.finish_round.reindex(last.index)).all()


def test_stat_fighters_belong_to_bout(t):
    s, f = t["fight_stats"], t["fights"].set_index("fight_id")
    red = f.red_id.reindex(s.fight_id).values
    blue = f.blue_id.reindex(s.fight_id).values
    assert ((s.fighter_id.values == red) | (s.fighter_id.values == blue)).all()
