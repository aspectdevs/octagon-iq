"""Tests for the next-card reader (src/upcoming.py) and the dashboard export (src/export.py).

The parsing tests use small hand-written copies of the Wikipedia and BestFightOdds formats,
so they run offline. The export tests use the processed data and the saved models.
"""
import datetime as dt
import json
import math

import numpy as np
import pandas as pd
import pytest
import requests

from src import export
from src.config import PROCESSED, WEB
from src.features import FEATURES, build, load_inputs
from src.train import MODELS
from src import upcoming
from src.upcoming import (attach_odds, bfo_date, consensus, parse_bfo, parse_card, parse_past, parse_scheduled,
                          same_person, short_location)

# ---------------------------------------------------------------- Wikipedia
LIST_PAGE = """==Scheduled events==
{| id="Scheduled events" class="sortable wikitable"
! scope="col" | Event
! scope="col" | Date
! scope="col" | Venue
! scope="col" | Location
! scope="col" | Ref.
|-
|UFC Fight Night 301
|{{dts|2027|Mar|6}}
|rowspan=2|[[UFC Apex|Meta Apex]]
|rowspan=2|[[Las Vegas, Nevada]], U.S.
|<ref>{{Cite web
|url=https://example.org/a|title=A}}</ref>
|-
|[[UFC 337]]
|{{dts|2027|Feb|20}}
|<ref>{{Cite web|url=https://example.org/b}}</ref>
|-
|[[UFC 336|UFC 336: Van vs. Kape]]
|{{dts|2027|Jan|30}}
|[[Scotiabank Arena]]
|[[Toronto]], Ontario, Canada
|<ref>x</ref>
|}

==Past events=="""

EVENT_PAGE = """{{Infobox MMA event
|name= UFC 999: Red vs. Blue
|date= {{start date|2027|3|6}}
|venue= [[T-Mobile Arena]]
|city= [[Paradise, Nevada]], United States
}}
==Fight card==
{{MMAevent}}
{{MMAevent card|Main card (Pay-per-view)}}
{{MMAevent bout
|Lightweight
|[[Anna Red (fighter)|Anna Red]] (c)
|vs.
|[[Beth Blue]]
|
|
|
|For the symbolic "[[List of UFC champions#BMF Title|BMF]]" title.<ref>x</ref>
}}
{{MMAevent bout
|Welterweight
|[[Carl Champ]] (c)
|vs.
|Dan Challenger
|
|
|
|For the [[UFC Welterweight Championship]].
}}
{{MMAevent bout
|Catchweight (165 lbs)
|Ed East
|vs.
|[[Fred West]]
|
|
|
|
}}
{{MMAevent card|Preliminary card (ESPN)|header=no}}
{{MMAevent bout
|Women's Strawweight
|Gia North
|vs.
|Hana South
|
|
|
|
}}
{{MMAevent card|Early preliminary card (UFC Fight Pass)|header=no}}
{{MMAevent bout
|Flyweight
|Ian Up Jr.
|vs.
|Jon Down
|
|
|
|
}}
"""


def test_parse_scheduled_handles_shared_cells_and_refs():
    ev = parse_scheduled(LIST_PAGE)
    assert [e["date"] for e in ev] == [dt.date(2027, 1, 30), dt.date(2027, 2, 20), dt.date(2027, 3, 6)]
    assert ev[0]["name"] == "UFC 336: Van vs. Kape" and ev[0]["page"] == "UFC 336"
    assert ev[1]["venue"] == "Meta Apex" and ev[1]["location"] == "Las Vegas, Nevada, U.S."   # rowspan carried
    assert ev[2]["page"] is None and ev[2]["name"] == "UFC Fight Night 301"
    assert short_location(ev[1]["location"]) == "Las Vegas, NV"
    assert short_location(ev[0]["location"]) == "Toronto, Canada"


def test_parse_card_slots_rounds_and_titles():
    info, bouts = parse_card(EVENT_PAGE)
    assert info["name"] == "UFC 999: Red vs. Blue" and info["date"] == dt.date(2027, 3, 6)
    assert [b["slot"] for b in bouts] == ["Main event", "Co-main", "Main card", "Prelim", "Early prelim"]
    assert [(b["red_name"], b["blue_name"]) for b in bouts][:2] == [("Anna Red", "Beth Blue"),
                                                                     ("Carl Champ", "Dan Challenger")]
    main, co = bouts[0], bouts[1]
    assert main["rounds"] == 5 and main["title_holder"] and not main["is_title"]   # BMF isn't a title for ufcstats
    assert co["rounds"] == 5 and co["is_title"]                                    # a real title: 5 rounds
    assert bouts[2]["rounds"] == 3 and bouts[2]["weight_class"] == "Catchweight (165 lbs)"
    assert bouts[4]["red_name"] == "Ian Up Jr."
    assert export.card_division(bouts[2]["weight_class"]) == "Catch Weight"
    assert export.card_division("Women's Strawweight") == "Women's Strawweight"


# ---------------------------------------------------------------- BestFightOdds
def _block(title, date, rows):
    body = "".join(
        f'<tr><th scope="row"><a href="/f"><span class="t-b-fcc">{name}</span></a></th>'
        + "".join(f'<td class="but-sg" data-li="[{bk},{side},{mu}]"><span id="o" class="bestbet">{p}</span>'
                  f'<span class="aru">▲</span></td>' for bk, p in prices.items())
        + "</tr>" for name, side, mu, prices in rows)
    return (f'<div class="table-outer-wrapper"><div class="table-div"><div class="table-header"><a href="/e">'
            f'<h1>{title} Odds</h1></a><span class="table-header-date">{date}</span></div>'
            f'<table class="odds-table odds-table-responsive-header"></table><table class="odds-table"><thead></thead>'
            f'<tbody>{body}<tr class="pr"><th scope="row">Over 1&#189; rounds</th>'
            f'<td class="but-sgp" data-li="[25,1,{rows[0][2]},32,0]"><span>-200</span></td></tr></tbody></table></div></div>')


BFO = (_block("UFC 999", "March 6th", [("Gia North", 1, "11", {21: "-150", 22: "-140", 23: "-160"}),
                                        ("Hana South", 2, "11", {21: "+130", 22: "+120", 23: "+140"})])
       + _block("UFC 999", "March 7th", [("Beth Blue", 1, "12", {21: "+200", 22: "+180"}),
                                         ("Anna Red", 2, "12", {21: "-240", 22: "-220", 24: "-500"})])
       + _block("UFC 1000", "March 14th", [("Zed A", 1, "13", {21: "-110"}), ("Zed B", 2, "13", {21: "-110"})])
       + _block("PFL 9", "March 6th", [("Yan A", 1, "14", {21: "-110"}), ("Yan B", 2, "14", {21: "-110"})]))


def test_parse_bfo_reads_both_blocks_of_one_event_only():
    mus = parse_bfo(BFO, dt.date(2027, 3, 6))
    assert sorted(tuple(m["names"]) for m in mus) == [("Beth Blue", "Anna Red"), ("Gia North", "Hana South")]
    m = next(m for m in mus if m["names"][0] == "Gia North")
    assert m["prices"][0] == {21: -150, 22: -140, 23: -160}       # prop rows ('Over 1.5 rounds') ignored


def test_bfo_date_picks_nearest_year():
    assert bfo_date("December 13th", dt.date(2026, 12, 12)) == dt.date(2026, 12, 13)
    assert bfo_date("January 2nd", dt.date(2026, 12, 30)) == dt.date(2027, 1, 2)
    assert bfo_date("Odds archive", dt.date(2026, 12, 30)) is None


def test_consensus_is_median_over_books_quoting_both_sides():
    a, b, n = consensus({21: -150, 22: -140, 23: -160}, {21: 130, 22: 120, 23: 140})
    assert (a, b, n) == (-150, 130, 3)
    a, b, n = consensus({21: -240, 22: -220, 24: -500}, {21: 200, 22: 180})   # book 24 quotes one side only
    assert n == 2 and -240 <= a <= -220


def test_attach_odds_turns_prices_to_face_the_card_red_corner():
    _, bouts = parse_card(EVENT_PAGE)
    attach_odds(bouts, parse_bfo(BFO, dt.date(2027, 3, 6)))
    main = bouts[0]                                   # card: Anna Red (red) vs Beth Blue; BFO lists Beth first
    assert main["odds_red"] < 0 < main["odds_blue"] and main["odds_books"] == 2
    assert bouts[3]["odds_red"] == -150 and bouts[3]["odds_blue"] == 130
    assert bouts[1]["odds_red"] is None              # no prices for this bout


def test_same_person():
    assert same_person("Christopher Ewert", "Chris Ewert")
    assert same_person("Roque Conceição Jr.", "Roque Conceicao")
    assert not same_person("Chris Ewert", "Chris Evans")
    assert not same_person("Alex Pereira", "Aline Pereira")
    assert not same_person("Jo Smith", "Joe Smith")          # too short to call a short form
    assert not same_person("Madonna", "Madonna")              # one word: never enough


# ---------------------------------------------------------------- skills
def test_percentile_midpoint_rule():
    np.testing.assert_allclose(export.percentile(pd.Series([3.0, 1.0, 2.0, 4.0])), [62.5, 12.5, 37.5, 87.5])
    np.testing.assert_allclose(export.percentile(pd.Series([1.0, 1.0])), [50.0, 50.0])


def _totals(n=12, minutes=None, slpm=None):
    """Synthetic career totals for n fighters in one division."""
    i = np.arange(n, dtype=float)
    minutes = np.full(n, 150.0) if minutes is None else np.asarray(minutes, float)
    slpm = 2.0 + 0.3 * i if slpm is None else np.asarray(slpm, float)
    T = pd.DataFrame({
        "minutes": minutes, "ctrl_seconds": minutes * 60, "kd": 0.02 * minutes, "sig_landed": slpm * minutes,
        "sig_att": slpm * minutes / (0.35 + 0.01 * i), "td_landed": 0.1 * minutes, "td_att": 0.25 * minutes,
        "sub_att": 0.05 * minutes, "ctrl_s": 0.2 * minutes * 60, "opp_sig_landed": 4 * minutes,
        "opp_sig_att": 9 * minutes, "opp_td_landed": 0.05 * minutes, "opp_td_att": 0.15 * minutes,
        "ko_win": 2.0, "fights": 10.0, "r1_att": 50.0, "r1_min": 10.0, "late_att": 40.0, "late_min": 10.0,
        "dec_win": 3.0, "decisions": 5.0}, index=[f"f{k}" for k in range(n)])
    return T


def test_skills_are_0_to_100_and_follow_the_measures():
    T = _totals()
    S = export.skill_table(T, pd.Series("Lightweight", index=T.index), T.index)
    assert set(export.SKILLS) <= set(S.columns)
    assert S[list(export.SKILLS)].min().min() >= 0 and S[list(export.SKILLS)].max().max() <= 100
    # higher output and higher accuracy in every row -> striking rises with i
    assert S.loc[T.index, "striking"].is_monotonic_increasing
    assert (S.pool == len(T)).all() and (S.division == "Lightweight").all()


def test_one_short_fight_cannot_top_the_division():
    # f11: 2 minutes at 10 strikes/min; everyone else: 150 minutes, the best at 6/min
    T = _totals(slpm=[2, 2.5, 3, 3.5, 4, 4.5, 5, 5.3, 5.6, 5.8, 6, 10],
                minutes=[150] * 11 + [2])
    S = export.skill_table(T, pd.Series("Lightweight", index=T.index), T.index)
    assert S.loc["f11", "m_slpm"] < S.loc["f10", "m_slpm"]     # shrunk to below the proven 6/min fighter


def test_debutants_get_no_skills():
    T = _totals()
    T.loc["f0", "minutes"] = 0.0
    S = export.skill_table(T, pd.Series("Lightweight", index=T.index), T.index)
    assert "f0" not in S.index and len(S) == len(T) - 1


def test_nearest_division():
    assert export.nearest_division(165, women=False) in ("Lightweight", "Welterweight")
    assert export.nearest_division(116, women=True) == "Women's Strawweight"
    assert "Strawweight" not in export.STANDARD                  # no men's strawweight in the UFC


# ---------------------------------------------------------------- scoring the card
needs_models = pytest.mark.skipif(not (MODELS / "prod_bundle.joblib").exists() or
                                  not (PROCESSED / "fights.parquet").exists(),
                                  reason="run `python -m src.train` first")


def _card(fights, swap=False):
    order = fights.sort_values(["date", "bout_seq"])[["date", "division", "red_id", "blue_id", "red_name", "blue_name"]]
    last, prev = order.iloc[-1], order.iloc[-2]
    b1 = {"weight_class": last.division, "red_id": last.red_id, "blue_id": last.blue_id, "red_name": last.red_name,
          "blue_name": last.blue_name, "is_title": False, "rounds": 5}
    b2 = {"weight_class": "Catchweight (165 lbs)", "red_id": prev.red_id, "blue_id": "new-test-debutant",
          "red_name": prev.red_name, "blue_name": "Test Debutant", "is_title": False, "rounds": 3}
    if swap:
        for b in (b1, b2):
            b["red_id"], b["blue_id"], b["red_name"], b["blue_name"] = b["blue_id"], b["red_id"], b["blue_name"], b["red_name"]
    date = pd.Timestamp(last.date).date() + dt.timedelta(days=21)
    return {"event": {"name": "Test card", "date": date}, "bouts": [b1, b2]}


@needs_models
def test_adding_the_card_changes_no_earlier_feature():
    fights, stats, fighters, params = load_inputs()
    F0, _ = build(fights, stats, fighters, params)
    card = _card(fights)
    F1, _ = build(pd.concat([fights, export.card_fights(card)], ignore_index=True), stats,
                  export.add_new_fighters(fighters, card), params)
    key = ["fight_id", "corner"]
    old = F0.set_index(key)[FEATURES].sort_index()
    new = F1[~F1.fight_id.str.startswith("next-")].set_index(key)[FEATURES].sort_index()
    pd.testing.assert_frame_equal(old, new)


@needs_models
def test_card_features_are_the_career_to_date():
    import joblib
    fights, stats, fighters, params = load_inputs()
    card = _card(fights)
    sc = export.score_card(card, fights, stats, fighters, params, joblib.load(MODELS / "prod_bundle.joblib"))
    cur = pd.read_parquet(PROCESSED / "elo_current.parquet").set_index("fighter_id")
    fid = card["bouts"][0]["red_id"]
    row = sc["F"].loc[(sc["fights"].fight_id.iloc[0], "red")]
    n = int(((fights.red_id == fid) | (fights.blue_id == fid)).sum())
    assert row.n_fights == n                                  # every past bout counted, the card bout not
    assert row.elo == pytest.approx(cur.loc[fid, "elo"])      # Elo after the latest bout
    deb = sc["F"].loc[(sc["fights"].fight_id.iloc[1], "blue")]
    assert deb.debut == 1 and deb.n_fights == 0 and deb.elo == 1500


@needs_models
def test_walkthrough_adds_up_and_corners_are_symmetric():
    import joblib
    fights, stats, fighters, params = load_inputs()
    bundle = joblib.load(MODELS / "prod_bundle.joblib")
    a = export.score_card(_card(fights), fights, stats, fighters, params, bundle)
    b = export.score_card(_card(fights, swap=True), fights, stats, fighters, params, bundle)
    T = bundle["temperature"]
    for fid in a["pred"].index:
        z = a["groups"].loc[fid].sum()
        assert z == pytest.approx(a["pred"].loc[fid, "logit"], abs=1e-9)
        assert 1 / (1 + math.exp(-z / T)) == pytest.approx(a["pred"].loc[fid, "p_red"], abs=1e-9)
        assert a["pred"].loc[fid, "p_red"] == pytest.approx(1 - b["pred"].loc[fid, "p_red"], abs=1e-9)
        six = a["pred"].loc[fid, export.SIX]
        assert six.sum() == pytest.approx(1.0) and six[:3].sum() == pytest.approx(a["pred"].loc[fid, "p_red"])


# ---------------------------------------------------------------- the JSON file
def test_check_rejects_broken_payloads():
    ok = {"model": {"temperature": 1.0},
          "fighters": [{"id": "a", "elo_history": [1500] * 6, "skills": None},
                       {"id": "b", "elo_history": [1500] * 6, "skills": None}],
          "bouts": [{"red_id": "a", "blue_id": "b", "red_name": "A", "p_red": 0.5, "score": 0.0,
                     "methods": {"red_ko": .1, "red_sub": .1, "red_dec": .3, "blue_dec": .3, "blue_sub": .1, "blue_ko": .1},
                     "contributions": [{"points": 0.2}, {"points": -0.2}]}]}
    export.check(ok)
    bad = json.loads(json.dumps(ok)); bad["bouts"][0]["methods"]["red_ko"] = 0.5
    with pytest.raises(AssertionError):
        export.check(bad)
    bad = json.loads(json.dumps(ok)); bad["bouts"][0]["contributions"][0]["points"] = 1.0
    with pytest.raises(AssertionError):
        export.check(bad)
    bad = json.loads(json.dumps(ok)); bad["bouts"][0]["blue_id"] = "zzz"
    with pytest.raises(AssertionError):
        export.check(bad)


def test_prediction_log_keeps_one_row_per_bout_per_day(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "LOG", tmp_path / "log.csv")
    bout = {"red_id": "a", "blue_id": "b", "red_name": "A", "blue_name": "B", "p_red": 0.6,
            "methods": dict.fromkeys(export.SIX, 1 / 6), "odds": {"red": -150, "blue": 130}}
    pay = lambda t, p: {"generated_at": t, "event": {"name": "E", "date": "2027-03-06"},
                        "model": {"name": "m", "trained_through": "2027-02-27"}, "bouts": [{**bout, "p_red": p}]}
    export.append_log(pay("2027-03-01T10:00:00Z", 0.6))
    export.append_log(pay("2027-03-01T18:00:00Z", 0.61))       # same day: replaces
    export.append_log(pay("2027-03-02T10:00:00Z", 0.62))       # next day: kept as history
    log = pd.read_csv(tmp_path / "log.csv")
    assert list(log.p_red) == [0.61, 0.62]


PRED = WEB / "data" / "predictions.json"


@pytest.mark.skipif(not PRED.exists(), reason="run `python -m src.export` first")
def test_predictions_json_matches_the_spec():
    d = json.loads(PRED.read_text(encoding="utf-8"))
    for k in ["generated_at", "model", "event", "fighters", "bouts", "disclaimer"]:
        assert k in d
    assert d["disclaimer"] == "Analysis only, not betting advice."
    for k in ["name", "test_log_loss", "test_accuracy", "temperature", "weights"]:
        assert k in d["model"]
    assert {"name", "date", "location"} <= set(d["event"])
    for f in d["fighters"]:
        assert {"id", "name", "nickname", "record", "age", "height_in", "reach_in", "stance", "elo", "elo_history",
                "skills", "tape"} <= set(f)
        assert f["skills"] is None or set(f["skills"]) == {"striking", "power", "wrestling", "grappling", "defense",
                                                           "cardio"}
        assert f["tape"] is None or set(f["tape"]) == {"sig_str_per_min", "str_acc_pct", "td_per_15", "td_def_pct",
                                                       "sub_att_per_15", "finish_rate_pct"}
    ids = {f["id"] for f in d["fighters"]}
    for b in d["bouts"]:
        assert {"slot", "rounds", "red_id", "blue_id", "p_red", "methods", "odds", "contributions"} <= set(b)
        assert b["red_id"] in ids and b["blue_id"] in ids
        assert set(b["methods"]) == set(export.SIX)
        assert b["odds"] is None or {"red", "blue"} <= set(b["odds"])
        for c in b["contributions"]:
            assert {"feature", "red_value", "blue_value", "points"} <= set(c)
    export.check(d)


def test_no_nan_turns_missing_numbers_into_null():
    raw = {"a": float("nan"), "b": [np.float64("nan"), np.inf, 1.5], "c": np.int64(3), "d": {"e": np.float32(2.5)}}
    clean = export.no_nan(raw)
    assert clean == {"a": None, "b": [None, None, 1.5], "c": 3, "d": {"e": 2.5}}
    json.dumps(clean, allow_nan=False)  # browsers' JSON.parse rejects NaN; this would raise if any were left


def test_dashboard_reads_only_fields_the_export_writes():
    """Step 7: the page renders from predictions.json, with no hard-coded sample data left."""
    import re
    page = (WEB / "index.html").read_text(encoding="utf-8")
    js = page[page.index("<script>"):page.rindex("</script>")]
    assert 'fetch("data/predictions.json"' in js
    for old in ["const F={", "const W=[", "const ELO=", "model=(a,b)", "Sample data", "placeholder weights", "placeholder formula", "Hand-set"]:
        assert old not in page, old
    d = json.loads(PRED.read_text(encoding="utf-8"))
    # D.x = top level, M.x = model block, T.x = track record: every key the page reads must exist
    for prefix, block in [("D", d), ("M", d["model"]), ("T", d["track_record"])]:
        used = set(re.findall(rf"\b{prefix}\.([a-z_]+)", js))
        assert used, prefix
        missing = used - set(block)
        assert not missing, f"{prefix}.{sorted(missing)} is read by the page but not written by src.export"


# ---------------------------------------------------------------- Step 8: unattended weekly runs
PAST_TABLE = """
{| id="Past events"  class="sticky-header sortable wikitable succession-box"
! scope="col" | #
! scope="col" | Event
! scope="col" | Date
! scope="col" | Venue
! scope="col" | Location
! scope="col" | Attendance
! scope="col" class=unsortable| Ref.
|-
|800
|[[UFC Fight Night: Adesanya vs. Kopylov]]
|{{dts|2026|Dec|5}}
|[[ANB Arena|anb Arena]]
|[[Riyadh]], Saudi Arabia
|rowspan=2 {{n/a}}
|<ref>{{Cite web|url=https://example.org/c|title=C}}</ref>
|-
|799
|[[UFC Fight Night: Prochazka vs. Stirling]]
|{{dts|2026|Nov|21}}
|[[Ali Bin Hamad al-Attiyah Arena]]
|[[Al Rayyan (city)|Al Rayyan]], Qatar
|<ref>{{Cite web
|url=https://example.org/d}}</ref>
|-
|798
|[[UFC 334|UFC 334: Gane vs. Hokit]]
|{{dts|2026|Nov|14}}
|[[Madison Square Garden]]
|[[New York City]], U.S.
|19,740
|<ref>x</ref>
|}"""


def test_parse_past_reads_completed_events_newest_first():
    ev = parse_past(LIST_PAGE + PAST_TABLE)
    assert [(e["name"], e["date"]) for e in ev] == [
        ("UFC Fight Night: Adesanya vs. Kopylov", dt.date(2026, 12, 5)),
        ("UFC Fight Night: Prochazka vs. Stirling", dt.date(2026, 11, 21)),
        ("UFC 334: Gane vs. Hokit", dt.date(2026, 11, 14))]
    assert parse_scheduled(LIST_PAGE + PAST_TABLE) == parse_scheduled(LIST_PAGE)   # tables kept apart
    assert parse_past(LIST_PAGE) == []


def test_bouts_with_an_unannounced_opponent_are_skipped():
    tba = "{{MMAevent bout\n|Bantamweight\n|Kai Known\n|vs.\n|TBA\n|\n|\n|\n|\n}}\n"
    page = EVENT_PAGE.replace("{{MMAevent card|Preliminary card", tba + "{{MMAevent card|Preliminary card")
    assert page != EVENT_PAGE
    assert parse_card(page) == parse_card(EVENT_PAGE)          # same bouts, same slots


def test_card_still_builds_when_the_odds_site_refuses(monkeypatch):
    pages = {"List of UFC events": LIST_PAGE + PAST_TABLE}
    monkeypatch.setattr(upcoming, "wiki_page", lambda title, refresh=False: (title, pages.get(title, EVENT_PAGE)))

    def refuse(url, cache_name, refresh=False, params=None):
        raise requests.ConnectionError("403 from a cloud server")
    monkeypatch.setattr(upcoming, "_get", refuse)
    monkeypatch.setattr(upcoming, "match_fighters", lambda bouts, date: pd.DataFrame())
    monkeypatch.setattr(upcoming, "write_report", lambda card: None)
    card = upcoming.get_card(today=dt.date(2027, 1, 1))
    assert len(card["bouts"]) == 5
    assert all(b["odds_red"] is None and b["odds_blue"] is None for b in card["bouts"])
    assert card["sources"]["odds_fetched_at"] is None
    assert card["sources"]["odds_error"].startswith("ConnectionError")
    assert card["past_events"][0] == {"name": "UFC Fight Night: Adesanya vs. Kopylov", "date": "2026-12-05"}


def test_data_status_lists_events_the_fight_data_is_missing():
    past = [{"name": "Later", "date": "2026-12-08"}, {"name": "Adesanya vs. Kopylov", "date": "2026-12-05"},
            {"name": "Prochazka vs. Stirling", "date": "2026-11-21"}, {"name": "UFC 334", "date": "2026-11-14"}]
    st = export.data_status(dt.date(2026, 11, 21), past, today=dt.date(2026, 12, 9))
    assert st["results_through"] == "2026-11-21"
    assert [e["name"] for e in st["missing_events"]] == ["Adesanya vs. Kopylov"]   # Dec 8 is still within the grace days
    assert export.data_status(dt.date(2026, 11, 21), past, today=dt.date(2026, 12, 6))["missing_events"] == []
    assert export.data_status(dt.date(2026, 12, 8), past, today=dt.date(2026, 12, 20))["missing_events"] == []
