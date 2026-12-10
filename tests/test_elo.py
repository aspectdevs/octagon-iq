"""Tests for the Elo rating engine (src/elo.py)."""
import pandas as pd
import pytest

from src.config import PROCESSED
from src.elo import EloParams, expected, k_factor, last_n, replay, update


def test_expected_is_symmetric_and_sensible():
    assert expected(1500, 1500) == 0.5
    assert expected(1600, 1500) + expected(1500, 1600) == pytest.approx(1.0)
    assert expected(1900, 1500) == pytest.approx(10 / 11)   # 400-point gap -> ~91%


def test_update_equal_ratings_k32():
    a, b = update(1500, 1500, 1.0, 32, 32)
    assert (a, b) == (1516, 1484)
    # a draw between equals changes nothing
    assert update(1500, 1500, 0.5, 32, 32) == (1500, 1500)


def test_update_conserves_points_when_k_equal():
    a, b = update(1620, 1480, 0.0, 32, 32)      # an upset
    assert a + b == pytest.approx(1620 + 1480)
    assert a < 1620 and b > 1480
    # upsets move ratings more than expected wins
    gain_upset = b - 1480
    gain_expected = update(1620, 1480, 1.0, 32, 32)[0] - 1620
    assert gain_upset > gain_expected


def test_k_factor_refinements():
    p = EloParams(k=32, finish_bonus=0.5, new_mult=2.0, new_fights=3)
    assert k_factor(p, n_prior=10, finish=False) == 32
    assert k_factor(p, n_prior=10, finish=True) == 48
    assert k_factor(p, n_prior=0, finish=False) == 64
    assert k_factor(p, n_prior=2, finish=True) == 96
    assert k_factor(p, n_prior=3, finish=False) == 32


def _bouts(rows):
    return pd.DataFrame(rows, columns=["fight_id", "date", "bout_seq", "red_id", "blue_id", "result", "method"]) \
             .assign(date=lambda d: pd.to_datetime(d.date))


def test_replay_order_and_results():
    f = _bouts([
        ("f2", "2020-01-01", 1, "A", "C", "red", "Decision"),     # same night, later bout
        ("f1", "2020-01-01", 0, "A", "B", "blue", "KO/TKO"),      # first bout of the night
        ("f3", "2020-02-01", 0, "B", "C", "nc", "Overturned"),
        ("f4", "2020-03-01", 0, "B", "C", "draw", "Decision"),
    ])
    out = replay(f, EloParams(k=32)).set_index("fight_id")
    assert list(out.index) == ["f1", "f2", "f3", "f4"]           # sorted by date, then card order
    assert out.loc["f1", ["red_elo_pre", "blue_elo_pre"]].tolist() == [1500, 1500]
    assert out.loc["f2", "red_elo_pre"] == 1484                   # A already lost f1 that night
    # a no contest changes nothing
    assert out.loc["f3", "red_elo_post"] == out.loc["f3", "red_elo_pre"]
    assert out.loc["f3", "blue_elo_post"] == out.loc["f3", "blue_elo_pre"]
    assert out.loc["f4", "red_n_prior"] == 2 and out.loc["f4", "blue_n_prior"] == 2


def test_last_n_pads_with_starting_rating():
    assert last_n([1516.0, 1530.0]) == [1500, 1500, 1500, 1500, 1516, 1530]
    assert last_n([float(x) for x in range(10)]) == [4, 5, 6, 7, 8, 9]
    assert last_n([]) == [1500] * 6


@pytest.mark.skipif(not (PROCESSED / "fights.parquet").exists(), reason="run `python -m src.clean` first")
@pytest.mark.parametrize("cutoff", ["2008-06-01", "2016-03-05", "2023-07-01"])
def test_no_lookahead_on_real_data(cutoff):
    """Deleting every fight after a cutoff must not change any pre-fight rating before it."""
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    p = EloParams(k=40, finish_bonus=0.25, new_mult=1.5, new_fights=5)
    full = replay(fights, p).set_index("fight_id")
    cut = replay(fights[fights.date < cutoff], p).set_index("fight_id")
    cols = ["red_elo_pre", "blue_elo_pre", "red_elo_post", "blue_elo_post", "red_n_prior", "blue_n_prior"]
    pd.testing.assert_frame_equal(full.loc[cut.index, cols], cut[cols])
