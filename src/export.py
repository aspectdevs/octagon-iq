"""Step 6: write web/data/predictions.json - everything the dashboard shows.

Usage:  python -m src.export [--refresh]      (--refresh ignores the 6-hour cache of card and odds pages)

1. The next card (src/upcoming.py): Wikipedia for who fights whom, BestFightOdds for the
   current prices, names matched to ufcstats IDs (see reports/upcoming_matching.md).
2. Each card bout is added to the fight history as a bout with no result yet, and the
   Step 3 feature code is rerun. Every feature only looks at earlier bouts, so the new rows
   see exactly what a fight-night prediction may see, and no older row changes.
3. The production model (models/prod_bundle.joblib: the chosen recipe refit on every bout
   to date, with the temperature fitted on 2023) gives P(red wins) and the six endings.
4. The walk-through: the model's score for a bout is a sum of one push per feature. The
   pushes are added up within 15 stat groups, so the rows add up exactly to the score,
   and P(red wins) = 1 / (1 + exp(-score / temperature)).
5. Skills (0-100): percentile ranks inside the weight class (formulas in SKILLS and the README).
6. Track record: the copy of the model frozen at the end of 2022, on every 2024+ bout (Step 5),
   and the live record: logged predictions graded against results (src/live.py).

Every number in the file is computed here or read from a file an earlier step wrote.
Also appends this card's predictions to data/prediction_log.csv, so that each prediction
is on record before the fight. Analysis only, not betting advice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import warnings

import joblib
import numpy as np
import pandas as pd

from . import live, upcoming
from .backfill import PREFIX as BACKUP_PREFIX
from .upcoming import card_division
from .config import DATA, PROCESSED, REFERENCE, REPORTS, VALID_START, WEB, WEIGHT_LIMITS
from .elo import last_n
from .features import _BASE_LABELS, FEATURE_GROUPS, appearances, build, feature_group, feature_label, load_inputs
from .odds import no_vig
from .train import MODELS, METHODS, TRAIN_START, predict_bouts

OUT = WEB / "data" / "predictions.json"
LOG = DATA / "prediction_log.csv"
DISCLAIMER = "Analysis only, not betting advice."
SKILL_ACTIVE_YEARS = 3      # skills are ranked among fighters with a UFC bout in the last 3 years
RESULTS_GRACE_DAYS = 2      # results normally reach the ufcstats CSVs within a day or two of an event
PRIOR_MINUTES = 15.0        # small samples: rates are computed as if the fighter had one extra
                            # average 15-minute fight (one extra 5-minute round for cardio)
RANKING_SIZE = 10
SIX = ["red_ko", "red_sub", "red_dec", "blue_dec", "blue_sub", "blue_ko"]
MEN = [d for d in WEIGHT_LIMITS if d != "Strawweight"]          # the UFC has no men's strawweight
WOMEN = ("Strawweight", "Flyweight", "Bantamweight", "Featherweight")
STANDARD = MEN + [f"Women's {d}" for d in WOMEN]
FULL_ROUNDS = ("3 Rnd (5-5-5)", "5 Rnd (5-5-5-5-5)")


def ensure_inputs() -> None:
    """A fresh clone runs `python -m src.train && python -m src.export`: run Step 5 if needed."""
    summary = REPORTS / "evaluation_summary.json"
    prod = MODELS / "prod_bundle.joblib"
    if not prod.exists() or not summary.exists() or summary.stat().st_mtime < prod.stat().st_mtime:
        from . import evaluate
        evaluate.main()


# --------------------------------------------------------------------------
# 1-3. The card as fights with no result yet, scored by the production model
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Start time: none of our sources publish it (Wikipedia and BestFightOdds give the date only, and
# UFC.com's terms forbid automated access), so it comes from an optional hand-kept file.
# --------------------------------------------------------------------------
EVENT_TIMES = REFERENCE / "event_times.csv"   # event_date,start_time,time_zone,what,source
                                               # e.g. 2026-12-12,9:00 PM,ET,Main card,where the time was read
ZONES = {"ET": "America/New_York", "EST": "America/New_York", "EDT": "America/New_York",
         "CT": "America/Chicago", "CST": "America/Chicago", "CDT": "America/Chicago",
         "MT": "America/Denver", "MST": "America/Denver", "MDT": "America/Denver",
         "PT": "America/Los_Angeles", "PST": "America/Los_Angeles", "PDT": "America/Los_Angeles",
         "UTC": "UTC", "GMT": "UTC"}


def parse_start(date: str, time: str, zone: str) -> dt.datetime:
    """('2026-12-12', '10:00 PM', 'ET') -> 2026-12-13 03:00 UTC. The date is the date in that time zone.
    Times: '22:00', '10 PM', '10:00 pm'. Zones: ET, CT, MT, PT, UTC (daylight saving is handled), or a
    name like 'Asia/Riyadh'."""
    from zoneinfo import ZoneInfo
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*([AP]M)?", str(time).strip().upper().replace(".", ""))
    if not m:
        raise ValueError(f"can't read the time {time!r} (write it like 10:00 PM or 22:00)")
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap:
        if not 1 <= h <= 12:
            raise ValueError(f"{time!r}: with AM/PM the hour must be 1-12")
        h = h % 12 + (12 if ap == "PM" else 0)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        raise ValueError(f"{time!r} is not a time of day")
    z = str(zone).strip()
    try:
        tz = ZoneInfo(ZONES.get(z.upper(), z))
    except Exception:
        raise ValueError(f"unknown time zone {zone!r} (use ET, CT, MT, PT or UTC)") from None
    d = dt.date.fromisoformat(str(date).strip())
    return dt.datetime(d.year, d.month, d.day, h, mi, tzinfo=tz).astimezone(dt.timezone.utc)


def event_start(event_date: dt.date, path=None) -> tuple[dict | None, str | None]:
    """The start time entered for this event in data/reference/event_times.csv: (start, problem)."""
    path = path or EVENT_TIMES
    if not path.exists():
        return None, None
    rows = pd.read_csv(path, dtype=str).fillna("")
    rows = rows[rows.event_date.str.strip() == str(event_date)]
    if rows.empty:
        return None, None
    r = rows.iloc[-1]
    try:
        utc = parse_start(r.event_date, r.start_time, r.time_zone)
    except ValueError as e:
        return None, f"event_times.csv, row for {event_date}: {e}"
    if abs((utc.date() - event_date).days) > 1:
        return None, f"event_times.csv, row for {event_date}: the time falls on {utc.date()} (UTC), not near the event date"
    note = str(r.get("source") or "").strip()
    return {"utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "what": str(r.get("what") or "").strip() or "Main card",
            "entered": f"{r.start_time.strip()} {r.time_zone.strip()}",
            "source": "data/reference/event_times.csv" + (f" ({note})" if note else "")}, None


def card_fights(card: dict) -> pd.DataFrame:
    e, bouts = card["event"], card["bouts"]
    date = pd.Timestamp(e["date"])
    rows = []
    for i, b in enumerate(bouts):
        div = card_division(b["weight_class"])
        rows.append({"fight_id": f"next-{date:%Y%m%d}-{i + 1:02d}", "event_id": f"next-{date:%Y%m%d}",
                     "event_name": e["name"], "date": date,
                     "bout_seq": len(bouts) - 1 - i,              # ufcstats order: main event last
                     "red_id": b["red_id"], "blue_id": b["blue_id"], "red_name": b["red_name"],
                     "blue_name": b["blue_name"], "division": div, "gender": "F" if div.startswith("Women") else "M",
                     "is_title": bool(b["is_title"]), "rounds_scheduled": float(b["rounds"]),
                     "result": None, "method": None, "fight_seconds": np.nan, "has_stats": False, "has_winner": False})
    return pd.DataFrame(rows)


def add_new_fighters(fighters: pd.DataFrame, card: dict) -> pd.DataFrame:
    """Debutants with no ufcstats profile get an empty one (the usual estimates fill it in)."""
    known, new = set(fighters.fighter_id), []
    for b in card["bouts"]:
        for c in ("red", "blue"):
            if b[f"{c}_id"] not in known:
                lim = WEIGHT_LIMITS.get(card_division(b["weight_class"]).replace("Women's ", ""))
                new.append({"fighter_id": b[f"{c}_id"], "name": b[f"{c}_name"], "weight_lb": lim})
    if not new:
        return fighters
    add = pd.DataFrame(new).reindex(columns=fighters.columns)
    add = add.astype({c: t for c, t in fighters.dtypes.items() if t.kind in "fM"})   # blank dates stay dates
    with warnings.catch_warnings():     # pandas 2.3 + numpy 2 warn inside concat when a date column is all blank
        warnings.simplefilter("ignore", DeprecationWarning)
        return pd.concat([fighters, add], ignore_index=True)


def score_card(card, fights, stats, fighters, params, bundle) -> dict:
    up = card_fights(card)
    F, mt = build(pd.concat([fights, up], ignore_index=True), stats, add_new_fighters(fighters, card), params)
    ids = list(up.fight_id)
    rows = mt[mt.fight_id.isin(ids)]
    pred = predict_bouts(bundle, rows).loc[ids]
    red = rows[rows.a_corner == "red"].set_index("fight_id").loc[ids]
    model = bundle["win"]
    groups = None
    if hasattr(model, "contributions"):                         # the logistic model splits exactly
        C = pd.DataFrame(model.contributions(red), index=ids, columns=model.features)
        groups = C.T.groupby(feature_group).sum().T
    return {"fights": up, "pred": pred, "red_rows": red, "groups": groups,
            "F": F[F.fight_id.isin(ids)].set_index(["fight_id", "corner"])}


# --------------------------------------------------------------------------
# 4. Walk-through rows: one per stat group, with the values a reader can check
# --------------------------------------------------------------------------
def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _pct(v):
    return f"{100 * v:.0f}%"


# group key feature -> (what the row shows, how to print it)
SHOW = {
    "elo": ("Elo rating", lambda v: f"{v:,.0f}"),
    "age": ("Age on fight night", lambda v: f"{v:.1f}"),
    "debut": ("UFC debut", lambda v: "Yes" if v >= 0.5 else "No"),
    "opp_elo_avg": ("Average Elo of past UFC opponents", lambda v: f"{v:,.0f}"),
    "days_since_last": ("Days since last UFC bout", lambda v: f"{v:,.0f}"),
    "reach_in": ("Reach", lambda v: f"{v:.0f}″"),
    "southpaw": ("Stance", None),
    "slpm_car": ("Sig. strikes landed per minute (UFC career)", lambda v: f"{v:.2f}"),
    "str_acc_car": ("Striking accuracy (UFC career)", _pct),
    "str_def_car": ("Striking defense (UFC career)", _pct),
    "finish_win_share": ("Share of UFC wins by finish", _pct),
    "finished_loss_share": ("Share of UFC losses by finish", _pct),
    "td15_car": ("Takedowns per 15 min (UFC career)", lambda v: f"{v:.2f}"),
    "td_def_car": ("Takedown defense (UFC career)", _pct),
    "ctrl_share_car": ("Share of fight time in control (UFC career)", _pct),
}


def display_value(key: str, F: pd.Series, raw: pd.Series | None) -> str:
    """The value printed in the walk-through for one fighter. '(est.)' marks a value the
    model had to estimate because ufcstats doesn't list it (see features.impute_profiles)."""
    if key == "southpaw":
        st = raw.get("stance") if raw is not None else None
        return st if isinstance(st, str) else "Orthodox (est.)"
    v = F.get(key)
    if _missing(v):
        return "—"
    text = SHOW[key][1](float(v))
    if key in ("reach_in",) and (raw is None or _missing(raw.get("reach_in"))):
        text += " (est.)"
    if key == "age" and (raw is None or pd.isna(raw.get("dob"))):
        text += " (est.)"
    return text


def walkthrough(fid: str, sc: dict, raw: pd.DataFrame) -> list[dict]:
    if sc["groups"] is None:
        return []
    Fr, Fb = sc["F"].loc[(fid, "red")], sc["F"].loc[(fid, "blue")]
    rr = raw.loc[Fr.fighter_id] if Fr.fighter_id in raw.index else None
    rb = raw.loc[Fb.fighter_id] if Fb.fighter_id in raw.index else None
    out = []
    for name, key, _bases in FEATURE_GROUPS:
        if name not in sc["groups"].columns:
            continue
        out.append({"feature": name, "shows": SHOW[key][0], "red_value": display_value(key, Fr, rr),
                    "blue_value": display_value(key, Fb, rb), "points": round(float(sc["groups"].loc[fid, name]), 4)})
    return sorted(out, key=lambda r: -abs(r["points"]))


# --------------------------------------------------------------------------
# 5. Skills: percentile ranks inside the weight class
# --------------------------------------------------------------------------
# component -> (numerator, denominator, how big the "one average fight" prior is, transform)
#   time : the prior is 15 minutes' worth of the denominator, at the division's average rate
#   round: the prior is one 5-minute round at the division's average rate
#   count: the prior is one bout (or one decision) at the division's average rate
COMPONENTS = {
    "slpm": ("sig_landed", "minutes", "time", 1),
    "str_acc": ("sig_landed", "sig_att", "time", 1),
    "kd15": ("kd", "minutes", "time", 15),
    "ko_rate": ("ko_win", "fights", "count", 1),
    "td15": ("td_landed", "minutes", "time", 15),
    "td_acc": ("td_landed", "td_att", "time", 1),
    "ctrl_share": ("ctrl_s", "ctrl_seconds", "time", 1),
    "sub15": ("sub_att", "minutes", "time", 15),
    "str_def": ("opp_sig_landed", "opp_sig_att", "time", -1),   # -1: report 1 - rate (defense)
    "td_def": ("opp_td_landed", "opp_td_att", "time", -1),
    "r1_output": ("r1_att", "r1_min", "round", 1),
    "late_output": ("late_att", "late_min", "round", 1),
    "dec_win_rate": ("dec_win", "decisions", "count", 1),
}
SKILLS = {   # skill -> the measures that are ranked and averaged (higher = better for every one)
    "striking": ["slpm", "str_acc"],
    "power": ["kd15", "ko_rate"],
    "wrestling": ["wrestling"],                # = takedowns per 15 min x takedown accuracy
    "grappling": ["ctrl_share", "sub15"],
    "defense": ["str_def", "td_def"],
    "cardio": ["late_vs_r1", "dec_win_rate"],   # late_vs_r1 = output in rounds 3+ / output in round 1
}


def career_totals(fights: pd.DataFrame, stats: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    """Each fighter's UFC career totals to date (every bout, no shrinking yet)."""
    a = appearances(fights, stats)
    g = a.groupby("fighter_id")
    T = g[["minutes", "ctrl_seconds", "kd", "sig_landed", "sig_att", "td_landed", "td_att", "sub_att", "ctrl_s",
           "opp_sig_landed", "opp_sig_att", "opp_td_landed", "opp_td_att", "win", "loss", "draw", "nc",
           "ko_win", "dec_win"]].sum()
    T["fights"] = g.size()
    T["decisions"] = (a.method.eq("Decision") & a.result.isin(["red", "blue"])).groupby(a.fighter_id).sum()
    T["last_fight"] = g.date.max()
    # pace by round, only for standard 5-minute rounds; a round's length is 5:00, or the finish time
    r = rounds.merge(fights[["fight_id", "finish_round", "finish_time_s", "time_format"]], on="fight_id")
    r = r[r.time_format.isin(FULL_ROUNDS) & (r["round"] <= r.finish_round)]
    r = r.assign(mins=np.where(r["round"] < r.finish_round, 300.0, r.finish_time_s) / 60.0)
    for name, part in (("r1", r[r["round"] == 1]), ("late", r[r["round"] >= 3])):
        pg = part.groupby("fighter_id")
        T[f"{name}_att"], T[f"{name}_min"] = pg.sig_att.sum(), pg.mins.sum()
    return T.fillna({c: 0.0 for c in ["r1_att", "r1_min", "late_att", "late_min"]})


def last_standard_division(fights: pd.DataFrame) -> pd.Series:
    long = pd.concat([fights[["date", "bout_seq", "red_id", "division"]].rename(columns={"red_id": "fighter_id"}),
                      fights[["date", "bout_seq", "blue_id", "division"]].rename(columns={"blue_id": "fighter_id"})])
    long = long[long.division.isin(STANDARD)].sort_values(["date", "bout_seq"])
    return long.groupby("fighter_id").division.last()


def nearest_division(lbs: float | None, women: bool) -> str:
    divs = [d for d in STANDARD if d.startswith("Women") == women]
    if lbs is None or _missing(lbs):
        return divs[len(divs) // 2]
    return min(divs, key=lambda d: abs(WEIGHT_LIMITS[d.replace("Women's ", "")] - lbs))


def percentile(s: pd.Series) -> pd.Series:
    """0-100: the share of the group below, counting ties as half (midpoint rule)."""
    return 100.0 * (s.rank(method="average") - 0.5) / s.notna().sum()


def skill_table(T: pd.DataFrame, division: pd.Series, members: pd.Index) -> pd.DataFrame:
    """Skills for every fighter in `members` (each assigned to one division in `division`)."""
    P = T.loc[members].assign(division=division.reindex(members))
    P = P[P.minutes > 0]
    parts = []
    for div, D in P.groupby("division"):
        X = pd.DataFrame(index=D.index)
        for comp, (num, den, kind, tr) in COMPONENTS.items():
            prior = D[num].sum() / D[den].sum() if D[den].sum() > 0 else 0.0
            k = {"time": PRIOR_MINUTES * D[den].sum() / D.minutes.sum(), "round": 5.0, "count": 1.0}[kind]
            rate = (D[num] + prior * k) / (D[den] + k)
            X[comp] = 1.0 - rate if tr == -1 else rate * tr
        X["wrestling"] = X.td15 * X.td_acc
        X["late_vs_r1"] = X.late_output / X.r1_output.replace(0, np.nan)
        out = pd.DataFrame(index=D.index)
        for skill, comps in SKILLS.items():
            avg = pd.concat([percentile(X[c]) for c in comps], axis=1).mean(axis=1)
            out[skill] = percentile(avg).round().astype(int)
        out = out.join(X.add_prefix("m_")).assign(division=div, pool=len(D))
        parts.append(out)
    return pd.concat(parts)


# --------------------------------------------------------------------------
# Assemble
# --------------------------------------------------------------------------
def _r(v, d=2):
    return None if _missing(v) else round(float(v), d)


def fighter_entry(fid, card_name, Frow, raw, cur, S, T, division, event_date) -> dict:
    r = raw.loc[fid] if fid in raw.index else pd.Series(dtype=object)
    dob = r.get("dob")
    age = None if dob is None or pd.isna(dob) else int((pd.Timestamp(event_date) - dob).days // 365.25)
    w, l, d = (int(Frow[c]) for c in ("wins", "losses", "draws"))
    nc = int(Frow.n_fights) - w - l - d
    hist = cur.loc[fid, "elo_last6"] if fid in cur.index else last_n([], 6)
    has = fid in S.index
    sk = {k: int(S.loc[fid, k]) for k in SKILLS} if has else None
    car = lambda c: None if Frow.n_fights == 0 else Frow[c]
    return {
        "id": fid, "name": card_name, "ufcstats_name": r.get("name") if isinstance(r.get("name"), str) else None,
        "nickname": r.get("nickname") if isinstance(r.get("nickname"), str) else "",
        "record": f"{w}-{l}-{d}", "record_scope": "UFC bouts only", "no_contests": nc,
        "ufc_fights": int(Frow.n_fights), "debut": bool(Frow.n_fights == 0),
        "last_fight": None if fid not in T.index else str(T.loc[fid, "last_fight"].date()),
        "age": age, "height_in": _r(r.get("height_in"), 0), "reach_in": _r(r.get("reach_in"), 0),
        "stance": r.get("stance") if isinstance(r.get("stance"), str) else None,
        "division": division,
        "elo": round(float(Frow.elo)), "elo_history": [round(float(x)) for x in hist],
        "skills": sk,
        "skills_pool": {"division": S.loc[fid, "division"], "fighters": int(S.loc[fid, "pool"])} if has else None,
        "skills_inputs": {c: _r(S.loc[fid, f"m_{c}"], 4) for c in
                          ["slpm", "str_acc", "kd15", "ko_rate", "td15", "td_acc", "ctrl_share", "sub15",
                           "str_def", "td_def", "late_vs_r1", "dec_win_rate"]} if has else None,
        "tape": None if Frow.n_fights == 0 else {
            "sig_str_per_min": _r(car("slpm_car")), "str_acc_pct": _r(100 * car("str_acc_car"), 0),
            "td_per_15": _r(car("td15_car")), "td_def_pct": _r(100 * car("td_def_car"), 0),
            "sub_att_per_15": _r(car("sub15_car")), "finish_rate_pct": _r(100 * car("finish_win_share"), 0)},
        "ufcstats_url": r.get("fighter_url") if isinstance(r.get("fighter_url"), str) else None,
    }


def rankings(cur: pd.DataFrame, T: pd.DataFrame, division: pd.Series, cutoff: pd.Timestamp) -> list[dict]:
    act = cur[(cur.last_fight >= cutoff)].set_index("fighter_id")
    act = act.assign(division=division.reindex(act.index)).dropna(subset=["division"])
    out = []
    for div in STANDARD:
        top = act[act.division == div].sort_values("elo", ascending=False).head(RANKING_SIZE)
        out.append({"division": div, "fighters": [
            {"rank": i + 1, "id": fid, "name": f["name"], "elo": round(float(f.elo)),
             "elo_history": [round(float(x)) for x in f.elo_last6],
             "record": f"{int(T.loc[fid, 'win'])}-{int(T.loc[fid, 'loss'])}-{int(T.loc[fid, 'draw'])}",
             "last_fight": str(f.last_fight.date())} for i, (fid, f) in enumerate(top.iterrows())]})
    return out


def track_record(fights: pd.DataFrame, summary: dict, hist: dict, n_features: int, n_events: int = 4) -> dict:
    tp = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    tp["event"] = fights.set_index("fight_id").event_name.reindex(tp.index)
    recent = []
    for date in sorted(tp.date.unique())[-n_events:]:
        g = tp[tp.date == date]
        recent.append({"date": str(pd.Timestamp(date).date()), "event": g.event.iloc[0], "bouts": [
            {"red_id": r.red_id, "blue_id": r.blue_id, "red_name": r.red_name, "blue_name": r.blue_name,
             "p_red": round(float(r.p_red), 4), "p_market": _r(r.p_market, 4), "red_won": int(r.red_won),
             "correct": bool((r.p_red > 0.5) == (r.red_won == 1))} for r in g.itertuples()]})
    return {"what": "Backtest. A copy of the model trained only on bouts up to the end of 2022 (temperature fitted on "
                    "2023), scored on every bout since 1 January 2024, none of which it saw.",
            "caveat": (f"The {n_features}-feature model was chosen after this test was first run "
                       f"({hist['first_run'][:10]}), so its score is slightly flattering; the model picked before the "
                       f"test ({hist['preregistered_features']} features) is shown alongside.")
                      if hist["chosen_after_test"] else "The model was fixed before this test was first run.",
            "period": summary["period"], "dashboard": summary["models"]["dashboard"],
            "preregistered": summary["models"]["preregistered"], "elo_formula": summary["models"]["elo_formula"],
            "with_odds": summary["with_odds"], "market": summary["market"], "by_year": summary["by_year"],
            "calibration": summary["calibration"], "method": summary["method"], "recent_events": recent,
            "live_log": "data/prediction_log.csv keeps every prediction made before a fight, for grading later."}


def test_history() -> dict:
    """What the Step 5 log says: was the dashboard model chosen after the test, and what was pre-registered?"""
    log = json.loads((REPORTS / "test_run_log.json").read_text())
    ch = joblib.load(MODELS / "challengers.joblib")
    pre = ch["models"][ch["preregistered"]]
    return {"chosen_after_test": bool(log.get("decisions_after_first_run")), "first_run": log.get("first_run"),
            "preregistered_features": len(getattr(pre, "features", []))}


def model_block(bundle: dict, summary: dict, hist: dict) -> dict:
    from .evaluate import typical_edge
    m = bundle["win"]
    weights = []
    if hasattr(m, "coef_"):
        for f, w, s in sorted(zip(m.features, m.coef_, m.scale_), key=lambda t: -abs(t[1])):
            weights.append({"feature": feature_label(f), "code": f, "group": feature_group(f), "weight": round(float(w), 4),
                            "typical_difference": typical_edge(f, float(s))})
    gi = {g["group"]: g for g in summary["groups"]}
    groups = []
    for name, key, bases in FEATURE_GROUPS:
        groups.append({"group": name, "shows": SHOW[key][0], "includes": [_BASE_LABELS[b] for b in bases],
                       "n_features": sum(1 for w in weights if w["group"] == name),
                       "avg_push_test": _r(gi.get(name, {}).get("avg_push"), 4)})
    d = summary["models"]["dashboard"]
    return {"name": "logreg-calibrated", "kind": bundle["spec"]["kind"], "n_features": len(weights),
            "description": f"Logistic regression on red-minus-blue differences of {len(weights)} pre-fight features, "
                           "no intercept, then divided by a temperature fitted on 2023 bouts.",
            "temperature": round(float(bundle["temperature"]), 4),
            "test_log_loss": round(d["log_loss"], 4), "test_accuracy": round(d["accuracy"], 4),
            "test_bouts": int(d["n"]), "test_period": summary["period"],
            "chosen_after_test": hist["chosen_after_test"],
            "preregistered": {"name": f"{hist['preregistered_features']}-feature logistic + calibration",
                              "test_log_loss": round(summary["models"]["preregistered"]["log_loss"], 4),
                              "test_accuracy": round(summary["models"]["preregistered"]["accuracy"], 4)},
            "market_same_bouts": {"n": int(summary["with_odds"]["market"]["n"]),
                                  "market_log_loss": round(summary["with_odds"]["market"]["log_loss"], 4),
                                  "model_log_loss": round(summary["with_odds"]["dashboard"]["log_loss"], 4),
                                  "market_accuracy": round(summary["with_odds"]["market"]["accuracy"], 4),
                                  "model_accuracy": round(summary["with_odds"]["dashboard"]["accuracy"], 4)},
            "trained_from": bundle.get("train_window", [TRAIN_START])[0], "trained_through": bundle["train_max_date"],
            "train_bouts": bundle.get("n_train_bouts"),
            # the copy the backtest scored: same recipe, trained only on bouts before the validation year
            "tested_copy_trained": [TRAIN_START, str(int(VALID_START[:4]) - 1)],
            "weights_note": "Weight = change in the score for a typical-sized difference (one standard deviation of "
                            "red minus blue). Related features share credit, so read the group totals.",
            "weights": weights, "groups": groups}


def append_log(payload: dict) -> None:
    rows = [{"generated_at": payload["generated_at"], "event": payload["event"]["name"],
             "event_date": payload["event"]["date"], "red_id": b["red_id"], "blue_id": b["blue_id"],
             "red_name": b["red_name"], "blue_name": b["blue_name"], "p_red": b["p_red"],
             **{k: b["methods"][k] for k in SIX},
             "odds_red": (b["odds"] or {}).get("red"), "odds_blue": (b["odds"] or {}).get("blue"),
             "model": payload["model"]["name"], "trained_through": payload["model"]["trained_through"]}
            for b in payload["bouts"]]
    new = pd.DataFrame(rows)
    old = pd.read_csv(LOG, dtype=str) if LOG.exists() else pd.DataFrame(columns=new.columns)
    both = pd.concat([old, new.astype(str)], ignore_index=True)
    both["_day"] = both.generated_at.str[:10]                    # keep one row per bout per day
    both = both.drop_duplicates(["event_date", "red_id", "blue_id", "_day"], keep="last").drop(columns="_day")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    both.to_csv(LOG, index=False)


def build_payload(card: dict) -> dict:
    fights, stats, fighters, params = load_inputs()
    rounds = pd.read_parquet(PROCESSED / "fight_stats_rounds.parquet")
    cur = pd.read_parquet(PROCESSED / "elo_current.parquet")
    bundle = joblib.load(MODELS / "prod_bundle.joblib")
    summary = json.loads((REPORTS / "evaluation_summary.json").read_text(encoding="utf-8"))
    hist = test_history()
    event_date = pd.Timestamp(card["event"]["date"])
    cutoff = event_date - pd.DateOffset(years=SKILL_ACTIVE_YEARS)

    sc = score_card(card, fights, stats, fighters, params, bundle)
    raw = add_new_fighters(fighters, card).set_index("fighter_id")
    T = career_totals(fights, stats, rounds)
    div = last_standard_division(fights)

    # weight class of each card fighter for this bout (a catchweight bout: the fighter's usual division)
    card_div = {}
    for b in card["bouts"]:
        d = card_division(b["weight_class"])
        for c in ("red", "blue"):
            fid = b[f"{c}_id"]
            women = d.startswith("Women")
            if d in STANDARD:
                card_div[fid] = d
            elif fid in div.index:
                card_div[fid] = div[fid]
            else:
                m = re.search(r"(\d+)\s*lb", b["weight_class"])
                card_div[fid] = nearest_division(float(m.group(1)) if m else raw.get("weight_lb", {}).get(fid), women)
    skill_div = div.copy()
    for fid, d in card_div.items():
        skill_div[fid] = d
    active = T.index[T.last_fight >= cutoff]
    members = active.union(pd.Index([f for f in card_div if f in T.index]))
    S = skill_table(T, skill_div, members)

    cur_by_id = cur.set_index("fighter_id")
    fighters_out, bouts_out, seen = [], [], set()
    for i, (b, fr) in enumerate(zip(card["bouts"], sc["fights"].itertuples())):
        fid = fr.fight_id
        p = sc["pred"].loc[fid]
        for c in ("red", "blue"):
            x = b[f"{c}_id"]
            if x not in seen:
                seen.add(x)
                Frow = sc["F"].loc[(fid, c)]
                fighters_out.append(fighter_entry(x, b[f"{c}_name"], Frow, raw, cur_by_id, S, T,
                                                  card_div[x], event_date))
        odds = None
        if b["odds_red"] is not None:
            fair, margin = no_vig(b["odds_red"], b["odds_blue"])
            odds = {"red": int(b["odds_red"]), "blue": int(b["odds_blue"]), "books": int(b["odds_books"]),
                    "p_red_no_vig": round(float(fair), 4), "margin": round(float(margin), 4)}
        bouts_out.append({
            "slot": b["slot"], "rounds": int(b["rounds"]), "weight_class": b["weight_class"],
            "is_title": bool(b["is_title"]), "note": b["note"],
            "red_id": b["red_id"], "blue_id": b["blue_id"], "red_name": b["red_name"], "blue_name": b["blue_name"],
            "p_red": round(float(p.p_red), 4),
            "score": round(float(p.logit), 4),
            "methods": {k: round(float(p[k]), 4) for k in SIX},
            "odds": odds,
            "contributions": walkthrough(fid, sc, raw)})

    data_through = str(fights.date.max().date())
    start, start_problem = event_start(event_date.date())
    if start_problem:
        print(f"   ! start time ignored: {start_problem}")
    wiki = fights.fight_id.str.startswith(BACKUP_PREFIX)
    backup = [{"name": n, "date": str(d.date()), "bouts": int(k)}
              for (d, n), k in fights[wiki].groupby(["date", "event_name"]).size().items()]
    stats_through = fights[~wiki].date.max().date()
    payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": DISCLAIMER,
        "data_through": data_through,
        "data_status": data_status(fights.date.max().date(), card.get("past_events", []),
                                   stats_through=stats_through, backup_events=backup),
        "model": (model := model_block(bundle, summary, hist)),
        "event": {"name": card["event"]["name"], "date": str(event_date.date()), "location": card["event"]["location"],
                  "venue": card["event"]["venue"], "start": start, "start_problem": start_problem},
        "fighters": fighters_out,
        "bouts": bouts_out,
        "upcoming_events": card["upcoming_events"],
        "rankings": {"rule": f"Current Elo, fighters with a UFC bout since {cutoff.date()}, by the division of their "
                             f"most recent bout", "divisions": rankings(cur, T, div, cutoff)},
        "track_record": track_record(fights, summary, hist, model["n_features"]),
        "live_record": live.grade(fights),
        "skills_method": {"rule": f"Percentile rank (0-100) inside the weight class, among fighters with a UFC bout "
                                  f"since {cutoff.date()}. Each skill averages the ranks of its measures, then ranks "
                                  "that average again, so 50 is the middle of the division.",
                          "small_samples": f"Every rate is computed as if the fighter also had one extra average "
                                           f"{PRIOR_MINUTES:.0f}-minute fight in that division, so a single bout "
                                           "can't put anyone at the top or bottom.",
                          "measures": SKILLS},
        "sources": {**card["sources"], "fights": "ufcstats.com, via the Greco1899/scrape_ufc_stats CSV snapshot"
                    + (f"; results after {stats_through} from Wikipedia event pages (no detailed stats)" if backup else ""),
                    "historical_odds": "Ultimate UFC Dataset (shortlikeafox/ultimate_ufc_dataset)"},
        "methods_order": SIX, "method_names": METHODS,
    }
    check(payload)
    return payload


def data_status(results_through: dt.date, past_events: list[dict], today: dt.date | None = None,
                stats_through: dt.date | None = None, backup_events: list[dict] | None = None) -> dict:
    """How current the fight history is.

    results_through: the last event with results (from ufcstats, or from Wikipedia via src/backfill.py).
    stats_through: the last event with detailed stats (ufcstats only). backup_events: events in between,
    whose results came from Wikipedia. missing_events: completed events (Wikipedia's 'Past events'
    table) that have no results in the data at all. The CSV snapshot can fall behind (its scraper
    stopped on 22 Nov 2026); the dashboard says so instead of quietly predicting from stale records.
    An event only counts as missing once RESULTS_GRACE_DAYS have passed."""
    today = today or dt.date.today()
    missing = sorted((e for e in past_events
                      if results_through < dt.date.fromisoformat(str(e["date"])) <= today - dt.timedelta(days=RESULTS_GRACE_DAYS)),
                     key=lambda e: e["date"])
    return {"results_through": str(results_through), "stats_through": str(stats_through or results_through),
            "backup_events": backup_events or [], "checked_on": str(today),
            "missing_events": [{"name": e["name"], "date": str(e["date"])} for e in missing],
            "rule": f"Missing: completed UFC events listed on Wikipedia, more than {RESULTS_GRACE_DAYS} days old, that "
                    f"are later than the last event with results. Their results, ratings and stats are not in the "
                    f"model's inputs yet. Backup: events after the last ufcstats event whose results (winner, method, "
                    f"round) were read from Wikipedia; they count for ratings and records, not for striking or "
                    f"grappling rates."}


def check(payload: dict) -> None:
    """Refuse to write a file that breaks the dashboard's assumptions."""
    T = payload["model"]["temperature"]
    ids = {f["id"] for f in payload["fighters"]}
    for b in payload["bouts"]:
        assert b["red_id"] in ids and b["blue_id"] in ids and b["red_id"] != b["blue_id"]
        assert 0.0 < b["p_red"] < 1.0
        assert abs(sum(b["methods"].values()) - 1.0) < 2e-3
        assert abs(sum(b["methods"][k] for k in SIX[:3]) - b["p_red"]) < 2e-3
        if b["contributions"]:
            score = sum(c["points"] for c in b["contributions"])
            assert abs(score - b["score"]) < 5e-3, (b["red_name"], score, b["score"])
            assert abs(1 / (1 + math.exp(-b["score"] / T)) - b["p_red"]) < 1e-3
    for f in payload["fighters"]:
        assert len(f["elo_history"]) == 6
        if f["skills"]:
            assert all(0 <= v <= 100 for v in f["skills"].values())


def no_nan(x):
    """Browsers can't parse NaN in JSON: turn missing numbers (e.g. a year with no odds) into null."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_report(payload: dict) -> None:
    L = ["# Predictions for the next card", "", f"Generated by `python -m src.export` at {payload['generated_at']}. "
         f"Fight data through {payload['data_through']}. {DISCLAIMER}", "",
         *([f"**Behind:** {len(miss)} completed event(s) not in the fight data yet: "
            + ", ".join(f"{e['name']} ({e['date']})" for e in miss) + ".", ""]
           if (miss := payload["data_status"]["missing_events"]) else []),
         *([f"**Backup results:** detailed stats run through {payload['data_status']['stats_through']}; results of "
            + ", ".join(f"{e['name']} ({e['date']})" for e in bk) + " come from Wikipedia (see reports/backfill.md).", ""]
           if (bk := payload["data_status"]["backup_events"]) else []),
         f"**{payload['event']['name']}**, {payload['event']['date']}, {payload['event']['location']}. "
         + (f"{payload['event']['start']['what']} starts {payload['event']['start']['entered']} "
            f"({payload['event']['start']['utc']})." if payload["event"]["start"]
            else "Start time: not entered in data/reference/event_times.csv"
                 + (f" ({payload['event']['start_problem']})." if payload["event"]["start_problem"] else ".")), "",
         "| Slot | Red | Model P(red) | Market P(red), no-vig | Blue | Most likely ending |", "|---|---|---|---|---|---|"]
    names = {"red_ko": "red by KO/TKO", "red_sub": "red by submission", "red_dec": "red by decision",
             "blue_dec": "blue by decision", "blue_sub": "blue by submission", "blue_ko": "blue by KO/TKO"}
    for b in payload["bouts"]:
        k = max(b["methods"], key=b["methods"].get)
        mk = f"{100 * b['odds']['p_red_no_vig']:.0f}%" if b["odds"] else "—"
        L.append(f"| {b['slot']} | {b['red_name']} | {100 * b['p_red']:.0f}% | {mk} | {b['blue_name']} | "
                 f"{names[k]} ({100 * b['methods'][k]:.0f}%) |")
    m = payload["model"]
    L += ["", f"Model: {m['n_features']}-feature logistic regression, temperature {m['temperature']}, refit on bouts "
          f"through {m['trained_through']}. On {m['test_bouts']} test bouts ({m['test_period'][0]} to "
          f"{m['test_period'][1]}) the frozen copy scored log loss {m['test_log_loss']} and picked {100 * m['test_accuracy']:.1f}% "
          f"of winners; the betting market did better on the bouts with odds "
          f"({m['market_same_bouts']['market_log_loss']} vs {m['market_same_bouts']['model_log_loss']})."]
    (REPORTS / "upcoming_predictions.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="fetch the card and odds again, ignoring the cache")
    args = ap.parse_args()
    ensure_inputs()
    card = upcoming.get_card(refresh=args.refresh)
    payload = build_payload(card)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(no_nan(payload), indent=1, ensure_ascii=False, default=str, allow_nan=False),
                   encoding="utf-8")
    append_log(payload)
    write_report(payload)
    live.write_report(payload["live_record"])
    print(f"Wrote {OUT.relative_to(OUT.parents[2])}: {payload['event']['name']}, {len(payload['bouts'])} bouts, "
          f"{len(payload['fighters'])} fighters ({OUT.stat().st_size / 1024:.0f} KB).")


if __name__ == "__main__":
    from src import export as _export     # run as the package module, so pickled classes resolve the same way
    _export.main()
