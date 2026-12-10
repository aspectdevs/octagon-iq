"""Tests for the backup results (src/backfill.py) and the live record (src/live.py).

Wikipedia pages are small hand-written copies of the real format, so these run offline. The
backfill tests match names against the processed ufcstats tables, like the export tests do.
"""
import datetime as dt
import math
import warnings

import numpy as np
import pandas as pd
import pytest
import requests

from src import backfill, export, live, upcoming
from src.backfill import complete, outcome, parse_results
from src.config import PROCESSED
from src.features import appearances, fighter_features, load_inputs
from src.upcoming import same_person

# ---------------------------------------------------------------- one completed event page
RESULTS_PAGE = """{{Infobox MMA event
|name = UFC Fight Night: Kopylov vs. Adesanya
}}
'''UFC Fight Night''' was a mixed martial arts event.<ref>{{Cite web|url=https://example.org|title=x}}</ref>

==Background==
A bout was cancelled.

==Results==
{{MMAevent}}
{{MMAevent card|Main card}}
{{MMAevent bout
|Middleweight
|[[Roman Kopylov]]
|def.
|[[Israel Adesanya]]
|Decision (unanimous) (49–46, 48–47, 48–47)
|5
|5:00
|
}}
{{MMAevent bout|Middleweight|[[Park Jun-yong]]|def.|Zzyzx Newguy|{{nowrap|TKO (punches)}}|2|4:03|<ref>{{Cite web|url=https://example.org/b|title=b}}</ref>}}
{{MMAevent card|Preliminary card|header=no}}
{{MMAevent bout
|Catchweight (150 lb)
|Fighter One
|draw
|Fighter Two
|Draw (majority) (29–28, 28–28, 28–28)
|3
|5:00
|
}}
{{MMAevent bout
|Women's Strawweight
|Fighter Three
|vs.
|Fighter Four
|No Contest (accidental eye poke)
|1
|0:31
|
}}
{{MMAevent end}}

==Bonus awards==
The following fighters received bonuses: {{MMAevent bout|not|a|bout}}
"""

UNFINISHED_PAGE = """==Results==
{{MMAevent card|Main card}}
{{MMAevent bout
|Lightweight
|[[Roman Kopylov]]
|def.
|[[Israel Adesanya]]
|KO (punch)
|1
|1:00
|
}}
{{MMAevent bout
|Lightweight
|A Person
|vs.
|B Person
|
|
|
|
}}
"""

LIST_PAGE = """==Past events==
{| id="Past events" class="sortable wikitable"
! # !! Event !! Date !! Venue !! Location !! Att. !! Ref.
|-
|800
|[[UFC Later Night]]
|{{dts|2026|Dec|12}}
|Venue
|Somewhere
|
|
|-
|799
|[[UFC Fight Night: Kopylov vs. Adesanya|UFC Fight Night: Kopylov vs. Adesanya]]
|{{dts|2026|Dec|5}}
|Venue
|Riyadh, Saudi Arabia
|
|
|-
|798
|[[UFC Already In]]
|{{dts|2026|Nov|21}}
|Venue
|Las Vegas, Nevada, U.S.
|
|
|}
"""


def test_results_section_is_read_with_winner_method_round_and_time():
    b = parse_results(RESULTS_PAGE)
    assert [x["red_name"] for x in b] == ["Roman Kopylov", "Park Jun-yong", "Fighter One", "Fighter Three"]
    assert [x["result"] for x in b] == ["red", "red", "draw", "nc"]           # winner listed first on Wikipedia
    assert [x["method"] for x in b] == ["Decision", "KO/TKO", "Decision", "Other"]
    assert [x["finish_round"] for x in b] == [5, 2, 3, 1]
    assert [x["finish_time_s"] for x in b] == [300, 243, 300, 31]
    assert [x["rounds"] for x in b] == [5, 3, 3, 3]                            # main event: five rounds
    assert b[1]["blue_name"] == "Zzyzx Newguy"                                 # one-line format, nested template
    assert complete(b)


def test_an_event_with_a_bout_still_to_be_fought_is_not_complete():
    b = parse_results(UNFINISHED_PAGE)
    assert len(b) == 2 and b[1]["result"] is None
    assert not complete(b)
    assert parse_results("==Background==\nNo results yet.") == []


@pytest.mark.parametrize("rel, method, want", [
    ("def.", "KO (punch)", ("red", "KO/TKO")), ("def.", "TKO (doctor stoppage)", ("red", "KO/TKO")),
    ("def.", "Submission (rear-naked choke)", ("red", "Submission")),
    ("def.", "Technical Submission (arm-triangle choke)", ("red", "Submission")),
    ("def.", "Decision (split)", ("red", "Decision")), ("def.", "DQ (illegal knee)", ("red", "DQ")),
    ("vs.", "Draw (majority)", ("draw", "Decision")), ("vs.", "No Contest (overturned)", ("nc", "Other")),
    ("vs.", "", (None, None))])
def test_outcome_mapping(rel, method, want):
    assert outcome(rel, method) == want


def test_reordered_names_are_the_same_person():
    assert same_person("Park Jun-yong", "JunYong Park")
    assert same_person("Park Jun-yong", "Jun Yong Park")
    assert not same_person("Park Jun-yong", "BoHyun Park")
    assert not same_person("Mairon Santos", "Gabriel Santos")


# ---------------------------------------------------------------- the backfill step on the real tables
@pytest.fixture(scope="module")
def base_tables():
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    fighters = pd.read_parquet(PROCESSED / "fighters.parquet")
    return (fights[~fights.fight_id.str.startswith(backfill.PREFIX)].reset_index(drop=True),
            fighters[~fighters.fighter_id.str.startswith(backfill.NEW_PREFIX)].reset_index(drop=True))


def _pages(monkeypatch, pages):
    monkeypatch.setattr(upcoming, "wiki_page", lambda title, refresh=False: (title, pages[title]))


def _id(fighters, name):
    return fighters.loc[fighters.name == name, "fighter_id"].item()


def test_backfill_adds_completed_events_newer_than_the_ufcstats_data(monkeypatch, base_tables):
    fights, fighters = base_tables
    last = fights.date.max().date()
    page_title = "UFC Fight Night: Kopylov vs. Adesanya"
    lst = LIST_PAGE.replace("2026|Nov|21", f"{last.year}|{last:%b}|{last.day}")   # the ufcstats data has this one
    _pages(monkeypatch, {"List of UFC events": lst, page_title: RESULTS_PAGE, "UFC Later Night": UNFINISHED_PAGE})
    today = max(last, dt.date(2026, 12, 5)) + dt.timedelta(days=10)
    out, fout, log = backfill.backfill(fights, fighters, today=today)

    new = out[out.fight_id.str.startswith(backfill.PREFIX)]
    if dt.date(2026, 12, 5) <= last:          # the snapshot already reaches this event: nothing to add
        assert new.empty
        return
    assert len(new) == 4 and len(out) == len(fights) + 4
    assert not new.has_stats.any()
    assert [e["name"] for e in log["added"]] == [page_title]
    assert [s["name"] for s in log["skipped"]] == ["UFC Later Night"]          # one bout still to be fought
    main = new[new.red_name == "Roman Kopylov"].iloc[0]
    assert main.red_id == _id(fighters, "Roman Kopylov") and main.blue_id == _id(fighters, "Israel Adesanya")
    assert main.winner_id == main.red_id and main.result == "red" and main.method == "Decision"
    assert main.bout_seq == new.bout_seq.max() and main.rounds_scheduled == 5 and main.fight_seconds == 1500
    park = new[new.red_name == "Park Jun-yong"].iloc[0]
    assert park.red_id == _id(fighters, "JunYong Park")                       # name parts in another order
    assert park.blue_id == "new-zzyzx-newguy"                                 # no ufcstats profile: debut id
    assert "new-zzyzx-newguy" in set(fout.fighter_id)
    assert set(new.result) == {"red", "draw", "nc"}
    assert new[new.result != "red"].winner_id.isna().all()
    assert new[new.red_name == "Fighter One"].division.item() == "Catch Weight"
    assert new[new.red_name == "Fighter Three"].gender.item() == "F"
    assert out.dtypes.equals(fights.dtypes)

    again, fagain, _ = backfill.backfill(out, fout, today=today)               # a second run adds nothing twice
    assert len(again) == len(out) and len(fagain) == len(fout)


def test_backfill_carries_on_without_wikipedia(monkeypatch, base_tables):
    fights, fighters = base_tables

    def down(title, refresh=False):
        raise requests.ConnectionError("Wikipedia unreachable")
    monkeypatch.setattr(upcoming, "wiki_page", down)
    out, fout, log = backfill.backfill(fights, fighters, today=dt.date(2027, 1, 1))
    assert len(out) == len(fights) and len(fout) == len(fighters)
    assert log["error"].startswith("ConnectionError") and log["added"] == []


def test_a_bout_without_stats_counts_for_record_and_elo_but_not_for_rates():
    """A backup row raises the fighter's fight count, wins and Elo, and leaves the career and
    recent-form rates exactly as they were. (The last-3 / last-5 windows count bouts, so there
    the backup bout takes a slot and the rate rests on one fewer bout with stats.)"""
    fights, stats, fighters, params = load_inputs()
    base = fights[~fights.fight_id.str.startswith(backfill.PREFIX)].reset_index(drop=True)
    kop = _id(fighters, "Roman Kopylov")
    last = base.date.max()
    extra = base[(base.red_id == kop) | (base.blue_id == kop)].tail(1).copy()
    extra["fight_id"], extra["date"], extra["bout_seq"] = "wiki-test-01", pd.Timestamp(last.date() + dt.timedelta(days=14)), 0
    extra["red_id"], extra["blue_id"] = kop, extra.blue_id.where(extra.blue_id != kop, extra.red_id)
    extra["result"], extra["winner_id"], extra["method"], extra["has_stats"] = "red", kop, "Decision", False
    probe = extra.copy()
    probe["fight_id"], probe["date"], probe["result"], probe["method"] = "probe-01", pd.Timestamp(last.date() + dt.timedelta(days=60)), None, None
    with warnings.catch_warnings():     # pandas 2.3 + numpy 2 warn inside concat when a date column has blanks
        warnings.simplefilter("ignore", DeprecationWarning)
        with_backup = pd.concat([base, extra, probe], ignore_index=True)
        without = pd.concat([base, probe], ignore_index=True)

    a = appearances(with_backup, stats)
    row = a[(a.fight_id == "wiki-test-01") & (a.fighter_id == kop)].iloc[0]
    assert not row.has_stats and row.minutes == 0 and row.win == 1

    F1 = fighter_features(with_backup, stats, fighters, params)
    F0 = fighter_features(without, stats, fighters, params)
    p1 = F1[(F1.fight_id == "probe-01") & (F1.fighter_id == kop)].iloc[0]
    p0 = F0[(F0.fight_id == "probe-01") & (F0.fighter_id == kop)].iloc[0]
    assert p1.n_fights == p0.n_fights + 1 and p1.wins == p0.wins + 1
    assert p1.elo > p0.elo                                                    # a win raises his rating
    assert p1.days_since_last < p0.days_since_last
    assert p1.minutes_car == p0.minutes_car
    for rate in ("slpm_car", "str_acc_car", "str_def_car", "td15_car", "td_def_car", "ctrl_share_car", "kd15_car",
                 "slpm_ewm", "sapm_ewm", "td15_ewm", "ctrl_share_ewm"):
        assert p1[rate] == pytest.approx(p0[rate], rel=1e-12, nan_ok=True), rate     # equal up to rounding


# ---------------------------------------------------------------- the live record
def _fights(rows):
    cols = ["fight_id", "date", "red_id", "blue_id", "red_name", "blue_name", "result", "method", "method_raw"]
    f = pd.DataFrame(rows, columns=cols)
    f["date"] = pd.to_datetime(f.date)
    return f


def _log(rows):
    cols = ["generated_at", "event", "event_date", "red_id", "blue_id", "red_name", "blue_name", "p_red",
            "odds_red", "odds_blue"]
    return pd.DataFrame(rows, columns=cols).astype(str)


FIGHTS = _fights([
    ["f1", "2027-01-10", "A", "B", "Al Alpha", "Bo Beta", "red", "KO/TKO", "KO/TKO"],              # A beat B
    ["f2", "2027-01-10", "D", "C", "Di Delta", "Cy Gamma", "red", "Decision", "Decision"],         # corners swapped: D beat C
    ["f3", "2027-01-10", "E", "real-id", "Ed Epsilon", "Jun Yong Park", "blue", "Submission", "Submission"],
    ["f4", "2027-01-10", "G", "H", "Gus Eta", "Hal Theta", "draw", "Decision", "Draw"],
])
LOG = _log([
    ["2027-01-06T15:00:00Z", "UFC X", "2027-01-10", "A", "B", "Al Alpha", "Bo Beta", "0.40", "-150", "130"],   # older
    ["2027-01-08T15:00:00Z", "UFC X", "2027-01-10", "A", "B", "Al Alpha", "Bo Beta", "0.70", "-150", "130"],   # graded
    ["2027-01-10T12:00:00Z", "UFC X", "2027-01-10", "A", "B", "Al Alpha", "Bo Beta", "0.10", "-150", "130"],   # fight day: ignored
    ["2027-01-08T15:00:00Z", "UFC X", "2027-01-10", "C", "D", "Cy Gamma", "Di Delta", "0.80", "nan", "nan"],
    ["2027-01-08T15:00:00Z", "UFC X", "2027-01-10", "E", "new-park-jun-yong", "Ed Epsilon", "Park Jun-yong", "0.30", "120", "-140"],
    ["2027-01-08T15:00:00Z", "UFC X", "2027-01-10", "G", "H", "Gus Eta", "Hal Theta", "0.55", "nan", "nan"],
    ["2027-01-08T15:00:00Z", "UFC X", "2027-01-10", "I", "J", "Ian Iota", "Jo Kappa", "0.60", "nan", "nan"],   # cancelled
    ["2027-01-20T15:00:00Z", "UFC Y", "2027-01-24", "K", "L", "Kim Lam", "Lu Mu", "0.50", "nan", "nan"],       # not fought yet
])


def test_live_record_grades_the_last_prediction_saved_before_fight_day():
    rec = live.grade(FIGHTS, LOG)
    bouts = {(b["red_id"], b["blue_id"]): b for e in rec["events"] for b in e["bouts"]}
    assert bouts[("A", "B")]["p_red"] == 0.70 and bouts[("A", "B")]["correct"] is True
    assert bouts[("C", "D")]["winner"] == "blue" and bouts[("C", "D")]["correct"] is False   # 80% on C, D won
    park = bouts[("E", "new-park-jun-yong")]                    # ID changed since; matched by name
    assert park["status"] == "graded" and park["winner"] == "blue" and park["correct"] is True
    assert bouts[("G", "H")]["status"] == "draw" and bouts[("G", "H")]["correct"] is None
    assert bouts[("I", "J")]["status"] == "not found"
    assert bouts[("K", "L")]["status"] == "pending"

    assert rec["graded"] == 3 and rec["correct"] == 2 and rec["no_winner"] == 1 and rec["not_found"] == 1
    assert rec["accuracy"] == round(2 / 3, 4)
    assert rec["log_loss"] == round(-(math.log(0.70) + math.log(0.20) + math.log(0.70)) / 3, 4)
    assert rec["brier"] == round(((0.70 - 1) ** 2 + (0.80 - 0) ** 2 + (0.30 - 0) ** 2) / 3, 4)
    m = rec["market"]                                           # odds on the A-B and E-Park bouts
    assert m["n"] == 2 and m["correct"] == 2 and m["model_correct"] == 2
    assert [e["status"] for e in rec["events"]] == ["pending", "graded"]   # newest first


def test_live_record_with_nothing_logged_yet():
    rec = live.grade(FIGHTS, _log([]))
    assert rec["graded"] == 0 and rec["accuracy"] is None and rec["events"] == [] and rec["market"] is None


def test_data_status_names_events_that_came_from_wikipedia():
    past = [{"name": "Adesanya vs. Kopylov", "date": "2026-12-05"}, {"name": "UFC 334", "date": "2026-11-14"}]
    bk = [{"name": "Adesanya vs. Kopylov", "date": "2026-12-05", "bouts": 14}]
    st = export.data_status(dt.date(2026, 12, 5), past, today=dt.date(2026, 12, 10),
                            stats_through=dt.date(2026, 11, 21), backup_events=bk)
    assert st["missing_events"] == [] and st["backup_events"] == bk
    assert st["results_through"] == "2026-12-05" and st["stats_through"] == "2026-11-21"
