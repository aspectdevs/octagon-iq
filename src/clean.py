"""Step 1b: parse the raw CSVs into tidy, typed tables.

Usage:  python -m src.clean

Writes to data/processed/:
    events.parquet             one row per event
    fighters.parquet           one row per fighter (tale of the tape)
    fights.parquet             one row per bout (red/blue IDs, result, method, ...)
    fight_stats.parquet        one row per fighter per bout (totals over rounds)
    fight_stats_rounds.parquet one row per fighter per round (needed for "cardio")
and a human-readable summary to reports/data_report.md.

Fighters are always identified by the ID at the end of their ufcstats URL,
never by name. Red corner = the fighter listed first in the bout name.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import PROCESSED, REFERENCE, REPORTS, WEIGHT_LIMITS
from .ingest import load_raw

# --------------------------------------------------------------------------
# Small parsers (each one is unit-tested in tests/test_parsing.py)
# --------------------------------------------------------------------------
MISSING = {"", "--", "---", "nan", "None"}


def _is_missing(s) -> bool:
    return s is None or (isinstance(s, float) and math.isnan(s)) or str(s).strip() in MISSING


def norm_name(s) -> str:
    """Collapse repeated spaces and trim: '  Jon  Jones ' -> 'Jon Jones'."""
    return re.sub(r"\s+", " ", str(s)).strip()


def url_id(url: str) -> str:
    """Last path segment of a ufcstats URL is a stable 16-hex-digit ID."""
    return str(url).strip().rstrip("/").rsplit("/", 1)[-1]


def parse_of(s) -> tuple[float, float]:
    """'45 of 98' -> (45, 98). Missing -> (nan, nan)."""
    if _is_missing(s):
        return (np.nan, np.nan)
    m = re.fullmatch(r"\s*(\d+)\s+of\s+(\d+)\s*", str(s))
    if not m:
        raise ValueError(f"unexpected 'X of Y' value: {s!r}")
    return (float(m.group(1)), float(m.group(2)))


def parse_mmss(s) -> float:
    """'3:21' -> 201 seconds. Missing ('--') -> nan."""
    if _is_missing(s):
        return np.nan
    m = re.fullmatch(r"\s*(\d+):(\d{2})\s*", str(s))
    if not m:
        raise ValueError(f"unexpected m:ss value: {s!r}")
    return float(int(m.group(1)) * 60 + int(m.group(2)))


def parse_height(s) -> float:
    """5' 11\" -> 71 inches. Missing -> nan."""
    if _is_missing(s):
        return np.nan
    m = re.fullmatch(r"\s*(\d+)'\s*(\d+(?:\.\d+)?)\"?\s*", str(s))
    if not m:
        raise ValueError(f"unexpected height: {s!r}")
    return float(int(m.group(1)) * 12 + float(m.group(2)))


def parse_reach(s) -> float:
    """'66\"' -> 66.0 inches. Missing -> nan."""
    if _is_missing(s):
        return np.nan
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\"?\s*", str(s))
    if not m:
        raise ValueError(f"unexpected reach: {s!r}")
    return float(m.group(1))


def parse_weight(s) -> float:
    """'155 lbs.' -> 155.0. Missing -> nan."""
    if _is_missing(s):
        return np.nan
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*lbs?\.?\s*", str(s))
    if not m:
        raise ValueError(f"unexpected weight: {s!r}")
    return float(m.group(1))


def parse_dob(s):
    """'Feb 01, 1994' -> Timestamp. Missing -> NaT."""
    if _is_missing(s):
        return pd.NaT
    return pd.to_datetime(str(s).strip(), format="%b %d, %Y")


def parse_outcome(s) -> str:
    """OUTCOME is read in bout-name order: 'W/L' means the first-listed (red) won."""
    return {"W/L": "red", "L/W": "blue", "D/D": "draw", "NC/NC": "nc"}[str(s).strip()]


def method_group(method: str) -> str:
    """Group the raw METHOD into the categories the model uses.

    KO/TKO     : 'KO/TKO', "TKO - Doctor's Stoppage"
    Submission : 'Submission'
    Decision   : 'Decision - Unanimous/Split/Majority'
    DQ         : 'DQ' (a win, but not a KO/sub/decision; excluded from the method model)
    Overturned : result later overturned (almost all are no contests)
    Other      : anything else, incl. 'Could Not Continue' (always a no contest in this data)
    """
    m = norm_name(method)
    if m in ("KO/TKO", "TKO - Doctor's Stoppage"):
        return "KO/TKO"
    if m == "Submission":
        return "Submission"
    if m.startswith("Decision"):
        return "Decision"
    if m == "DQ":
        return "DQ"
    if m == "Overturned":
        return "Overturned"
    return "Other"


_DIVISIONS = ["Light Heavyweight", "Heavyweight", "Strawweight", "Flyweight", "Bantamweight",
              "Featherweight", "Lightweight", "Welterweight", "Middleweight"]


def parse_weight_class(s) -> dict:
    """'UFC Women's Flyweight Title Bout' -> division "Women's Flyweight", is_title True, gender F."""
    raw = norm_name(s)
    women = "Women's" in raw
    division = next((d for d in _DIVISIONS if d in raw), None)
    if division is None:
        if "Catch" in raw:
            division = "Catch Weight"
        elif "Open" in raw or "Superfight" in raw or "Tournament" in raw:
            # 'UFC 2 Tournament Title Bout' etc.: the early tournaments had no weight classes
            division = "Open Weight"
        else:
            division = "Unknown"
    elif women:
        division = f"Women's {division}"
    is_title = (("Title" in raw or "Championship" in raw) and raw.startswith("UFC")
                and "Tournament" not in raw)
    return {"division": division, "is_title": is_title, "gender": "F" if women else "M",
            "is_tournament_final": "Tournament" in raw}


def round_lengths(time_format) -> list[int] | None:
    """'3 Rnd (5-5-5)' -> [5, 5, 5] minutes; '1 Rnd + OT (12-3)' -> [12, 3]; 'No Time Limit' -> None."""
    m = re.search(r"\(([\d\-]+)\)", str(time_format))
    return [int(x) for x in m.group(1).split("-")] if m else None


def scheduled_rounds(time_format) -> float:
    """Number of regulation rounds: '5 Rnd (5-5-5-5-5)' -> 5; '1 Rnd + OT (12-3)' -> 1."""
    m = re.match(r"\s*(\d+)\s*Rnd", str(time_format))
    return float(m.group(1)) if m else np.nan


def fight_seconds(end_round: int, end_time_s: float, lengths: list[int] | None) -> float:
    """Total time fought: full minutes of all earlier rounds plus the clock in the last one."""
    if lengths is None:
        return end_time_s if end_round == 1 else np.nan
    return float(sum(lengths[: end_round - 1]) * 60 + end_time_s)


# --------------------------------------------------------------------------
# Building the tables
# --------------------------------------------------------------------------
_STAT_OF_COLS = {  # raw column -> output prefix
    "SIG.STR.": "sig", "TOTAL STR.": "total", "TD": "td", "HEAD": "head", "BODY": "body",
    "LEG": "leg", "DISTANCE": "distance", "CLINCH": "clinch", "GROUND": "ground",
}


def build_events(raw: dict) -> pd.DataFrame:
    ev = raw["events"]
    return pd.DataFrame({
        "event_id": ev.URL.map(url_id),
        "event_name": ev.EVENT.map(norm_name),
        "date": pd.to_datetime(ev.DATE.str.strip(), format="%B %d, %Y"),
        "location": ev.LOCATION.map(norm_name),
        "event_url": ev.URL.str.strip(),
    }).sort_values("date").reset_index(drop=True)


def build_fighters(raw: dict) -> pd.DataFrame:
    fi = raw["fighters"].copy()
    tt = raw["tott"].copy()
    fi["name"] = (fi.FIRST.fillna("") + " " + fi.LAST.fillna("")).map(norm_name)
    tt["tott_name"] = tt.FIGHTER.fillna("").map(norm_name)
    df = fi[["URL", "name", "FIRST", "LAST", "NICKNAME"]].merge(
        tt[["URL", "tott_name", "HEIGHT", "WEIGHT", "REACH", "STANCE", "DOB"]], on="URL", how="outer")
    df["name"] = df["name"].where(df["name"].fillna("") != "", df["tott_name"])
    out = pd.DataFrame({
        "fighter_id": df.URL.map(url_id),
        "name": df["name"],
        "alt_name": df["tott_name"].where(df["tott_name"] != df["name"]),
        "nickname": df.NICKNAME.map(lambda s: None if _is_missing(s) else norm_name(s)),
        "height_in": df.HEIGHT.map(parse_height),
        "weight_lb": df.WEIGHT.map(parse_weight),
        "reach_in": df.REACH.map(parse_reach),
        "stance": df.STANCE.map(lambda s: None if _is_missing(s) else norm_name(s)),
        "dob": df.DOB.map(parse_dob),
        "fighter_url": df.URL.str.strip(),
    })
    out["dob"] = pd.to_datetime(out["dob"])
    return out.sort_values("name").reset_index(drop=True)


def _name_index(raw: dict) -> dict[str, set[str]]:
    """Every spelling we know for a fighter -> set of fighter URLs with that spelling."""
    idx: dict[str, set[str]] = defaultdict(set)
    fi, tt = raw["fighters"], raw["tott"]
    for first, last, url in zip(fi.FIRST.fillna(""), fi.LAST.fillna(""), fi.URL):
        idx[norm_name(f"{first} {last}")].add(url.strip())
    for name, url in zip(tt.FIGHTER.fillna(""), tt.URL):
        if norm_name(name):
            idx[norm_name(name)].add(url.strip())
    # Hand-checked spellings used in bout names that match no profile
    # (e.g. 'Rafael Cerquiera' for profile 'Rafael Cerqueira').
    alias_path = REFERENCE / "name_aliases.csv"
    if alias_path.exists():
        for r in pd.read_csv(alias_path, dtype=str).itertuples():
            idx[norm_name(r.alias)].add(r.fighter_url.strip())
    return idx


def score_candidate(weight_lb: float, dob, fight_date, division: str) -> float:
    """Lower = more likely that this profile is the fighter in this bout.

    Used only when two different fighters share a name. Two pieces of evidence
    already in the data:
      * weight: distance (lb) between the profile's listed weight and the
        division's limit (unknown weight counts as 50 lb off);
      * age: under 18 is impossible (+1000); past 40 it gets steadily less
        likely, so each year over 40 counts like 10 lb of weight mismatch.
        (Not a hard cut-off: Randy Couture fought at 47.)
    """
    limit = WEIGHT_LIMITS.get(division.replace("Women's ", ""), np.nan)
    score = 50.0 if (np.isnan(limit) or np.isnan(weight_lb)) else abs(weight_lb - limit)
    if pd.notna(dob):
        age = (fight_date - dob).days / 365.25
        if age < 18:
            score += 1000
        score += 10 * max(0.0, age - 40)
    return score


def _resolve_duplicates(needed: list[tuple], name_idx, fighters: pd.DataFrame,
                        log: dict) -> dict[tuple[str, str], str]:
    """Decide which same-named fighter was in each bout.

    needed: list of (name, fight_id, division, date).
    1) a manual override in data/reference/duplicate_name_overrides.csv, if any;
    2) otherwise the candidate with the best score_candidate().
    Every decision, with its evidence, is written to
    reports/duplicate_name_assignments.csv so a human can review it.
    (We'd prefer to read each fighter's profile page, but ufcstats.com now
    serves a bot challenge to scripts, and we don't try to get around that.)
    """
    ov_path = REFERENCE / "duplicate_name_overrides.csv"
    overrides = {}
    if ov_path.exists():
        overrides = {(r.name, r.fight_id): r.fighter_url
                     for r in pd.read_csv(ov_path, dtype=str).itertuples()}
    f = fighters.set_index("fighter_url")
    out, audit = {}, []
    for name, fight_id, division, date in needed:
        cands = sorted(name_idx[name])
        scores = {u: score_candidate(f.weight_lb.get(u, np.nan), f.dob.get(u, pd.NaT), date, division)
                  for u in cands}
        ranked = sorted(cands, key=scores.get)
        if (name, fight_id) in overrides:
            url, source = overrides[(name, fight_id)], "manual_override"
        elif len(ranked) > 1 and scores[ranked[0]] == scores[ranked[1]]:
            raise ValueError(f"can't tell which '{name}' fought in {fight_id}: add a row to {ov_path}")
        else:
            url, source = ranked[0], "weight_age_rule"
        out[(name, fight_id)] = url
        log[source] = log.get(source, 0) + 1
        audit.append({"name": name, "fight_id": fight_id, "date": date.date(), "division": division,
                      "chosen_id": url_id(url), "chosen_weight_lb": f.weight_lb.get(url),
                      "chosen_nickname": f.nickname.get(url), "source": source,
                      "scores": "; ".join(f"{url_id(u)}={scores[u]:g}" for u in ranked)})
    REPORTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).sort_values(["name", "date"]).to_csv(
        REPORTS / "duplicate_name_assignments.csv", index=False)
    return out


NEW_FIGHTER_GRACE_DAYS = 45   # the fighter list can lag a debut by a few days; older gaps are real errors


def unlisted_bouts(unresolved: list[tuple], newest: pd.Timestamp) -> set[str]:
    """unresolved: (name, fight_id, date) for bout names with no fighter record. A bout from the last
    NEW_FIGHTER_GRACE_DAYS before the newest event is left out for now (a debut the source's fighter
    list doesn't have yet; the next run picks it up). An older one means a name-matching bug: raise."""
    old = [(n, f) for n, f, d in unresolved if (newest - d).days > NEW_FIGHTER_GRACE_DAYS]
    if old:
        raise ValueError(f"fighter names with no fighter record: {old[:10]}")
    return {f for _, f, _ in unresolved}


def build_fights(raw: dict, events: pd.DataFrame, fighters: pd.DataFrame, report: dict) -> pd.DataFrame:
    res = raw["results"].copy()
    report["raw_result_rows"] = len(res)
    res["event_name"] = res.EVENT.map(norm_name)
    res["fight_id"] = res.URL.map(url_id)
    # Order within the event: the CSV lists the main event first, so the
    # last row of an event was the first fight of the night.
    res["_row"] = np.arange(len(res))
    res["bout_seq"] = res.groupby("event_name")["_row"].rank(ascending=False).astype(int) - 1

    # (a) same fight listed under an old and a new event name -> keep one
    res["_known_event"] = res.event_name.isin(set(events.event_name))
    before = len(res)
    res = res.sort_values(["_known_event", "_row"], ascending=[False, True]).drop_duplicates("fight_id")
    report["dropped_duplicate_listing"] = before - len(res)

    # (b) attach the event date; drop bouts whose event isn't in the event list
    res = res.merge(events[["event_name", "event_id", "date", "location"]], on="event_name", how="left")
    missing_event = res.date.isna()
    report["dropped_no_event_date"] = int(missing_event.sum())
    report["dropped_no_event_date_list"] = sorted(set(res.loc[missing_event, "event_name"]))
    res = res[~missing_event].copy()

    # (c) red/blue fighter names -> IDs
    names = res.BOUT.map(norm_name).str.split(" vs. ", n=1, regex=False)
    res["red_name"], res["blue_name"] = names.str[0].map(norm_name), names.str[1].map(norm_name)
    wc = pd.DataFrame(res.WEIGHTCLASS.map(parse_weight_class).tolist(), index=res.index)
    res = pd.concat([res, wc], axis=1)

    name_idx = _name_index(raw)
    needed, unresolved = [], []
    for r in res.itertuples():
        for nm in (r.red_name, r.blue_name):
            n = len(name_idx.get(nm, ()))
            if n > 1:
                needed.append((nm, r.fight_id, r.division, r.date))
            elif n == 0:
                unresolved.append((nm, r.fight_id, r.date))
    skip = unlisted_bouts(unresolved, res.date.max())
    report["dropped_fighter_not_listed_yet"] = sorted({f"{n} ({d.date()})" for n, _, d in unresolved})
    if skip:
        print(f"   left out for now, fighter not in the fighter list yet: {report['dropped_fighter_not_listed_yet']}")
        res = res[~res.fight_id.isin(skip)].copy()
        needed = [x for x in needed if x[1] not in skip]
    dup_log: dict = {}
    dup_map = _resolve_duplicates(needed, name_idx, fighters, dup_log)
    report["duplicate_name_bouts_resolved"] = dup_log
    report["duplicate_names"] = sorted({x[0] for x in needed})

    def to_id(name, fight_id):
        urls = name_idx[name]
        url = next(iter(urls)) if len(urls) == 1 else dup_map[(name, fight_id)]
        return url_id(url)

    res["red_id"] = [to_id(n, f) for n, f in zip(res.red_name, res.fight_id)]
    res["blue_id"] = [to_id(n, f) for n, f in zip(res.blue_name, res.fight_id)]

    # (d) result, method, timing
    res["result"] = res.OUTCOME.map(parse_outcome)
    res["winner_id"] = np.select([res.result == "red", res.result == "blue"], [res.red_id, res.blue_id], None)
    res["method_raw"] = res.METHOD.map(norm_name)
    res["method"] = res.METHOD.map(method_group)
    res["finish_round"] = res.ROUND.astype(int)
    res["finish_time_s"] = res.TIME.map(parse_mmss)
    lengths = res["TIME FORMAT"].map(round_lengths)
    res["rounds_scheduled"] = res["TIME FORMAT"].map(scheduled_rounds)
    res["fight_seconds"] = [fight_seconds(r, t, L) for r, t, L in zip(res.finish_round, res.finish_time_s, lengths)]

    fights = pd.DataFrame({
        "fight_id": res.fight_id, "event_id": res.event_id, "event_name": res.event_name,
        "date": res.date, "bout_seq": res.bout_seq,
        "red_id": res.red_id, "blue_id": res.blue_id, "red_name": res.red_name, "blue_name": res.blue_name,
        "division": res.division, "gender": res.gender, "is_title": res.is_title,
        "is_tournament_final": res.is_tournament_final, "weight_class_raw": res.WEIGHTCLASS.map(norm_name),
        "rounds_scheduled": res.rounds_scheduled, "time_format": res["TIME FORMAT"].map(norm_name),
        "result": res.result, "winner_id": res.winner_id, "method": res.method, "method_raw": res.method_raw,
        "finish_round": res.finish_round, "finish_time_s": res.finish_time_s, "fight_seconds": res.fight_seconds,
        "referee": res.REFEREE.map(lambda s: None if _is_missing(s) else norm_name(s)),
        "details": res.DETAILS.map(lambda s: None if _is_missing(s) else norm_name(s)),
        "fight_url": res.URL.str.strip(),
    })
    return fights.sort_values(["date", "bout_seq"]).reset_index(drop=True)


def build_stats(raw: dict, fights: pd.DataFrame, report: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = raw["stats"].copy()
    report["raw_stat_rows"] = len(st)
    empty = st.FIGHTER.isna()
    report["stat_rows_empty"] = int(empty.sum())
    st = st[~empty].copy()
    st["event_name"], st["bout"] = st.EVENT.map(norm_name), st.BOUT.map(norm_name)
    st["FIGHTER"] = st.FIGHTER.map(norm_name)

    # (event, bout) -> fight_id. Two bouts share the same event+names (a same-night
    # rematch at UFC Ultimate Japan); their round rows can't be told apart, so drop them.
    fd = raw["fight_details"]
    key = pd.DataFrame({"event_name": fd.EVENT.map(norm_name), "bout": fd.BOUT.map(norm_name),
                        "fight_id": fd.URL.map(url_id)}).drop_duplicates()
    amb = key.groupby(["event_name", "bout"]).fight_id.transform("nunique") > 1
    report["stats_ambiguous_bouts"] = sorted(set(key.loc[amb, "event_name"] + " | " + key.loc[amb, "bout"]))
    key = key[~amb]
    st = st.merge(key, on=["event_name", "bout"], how="inner")
    st = st.drop_duplicates(["fight_id", "ROUND", "FIGHTER"])  # renamed-event copies
    st = st[st.fight_id.isin(fights.fight_id)]

    f = fights.set_index("fight_id")
    red = st.FIGHTER.values == f.loc[st.fight_id, "red_name"].values
    blue = st.FIGHTER.values == f.loc[st.fight_id, "blue_name"].values
    report["stat_rows_name_not_in_bout"] = int((~red & ~blue).sum())
    st = st[red | blue].copy()
    st["corner"] = np.where(red[red | blue], "red", "blue")
    st["fighter_id"] = np.where(st.corner == "red", f.loc[st.fight_id, "red_id"].values,
                                f.loc[st.fight_id, "blue_id"].values)
    st["opponent_id"] = np.where(st.corner == "red", f.loc[st.fight_id, "blue_id"].values,
                                 f.loc[st.fight_id, "red_id"].values)

    rounds = pd.DataFrame({
        "fight_id": st.fight_id.values, "fighter_id": st.fighter_id.values,
        "opponent_id": st.opponent_id.values, "corner": st.corner.values,
        "round": st.ROUND.str.extract(r"(\d+)")[0].astype(int).values,
        "kd": st.KD.astype(float).values,
    })
    for col, prefix in _STAT_OF_COLS.items():
        landed, att = zip(*st[col].map(parse_of))
        rounds[f"{prefix}_landed"], rounds[f"{prefix}_att"] = landed, att
    rounds["sub_att"] = st["SUB.ATT"].astype(float).values
    rounds["rev"] = st["REV."].astype(float).values
    rounds["ctrl_s"] = st.CTRL.map(parse_mmss).values
    report["stat_rounds_ctrl_missing"] = int(rounds.ctrl_s.isna().sum())
    rounds = rounds.sort_values(["fight_id", "corner", "round"]).reset_index(drop=True)

    num = [c for c in rounds.columns if c not in ("fight_id", "fighter_id", "opponent_id", "corner", "round")]
    totals = rounds.groupby(["fight_id", "fighter_id", "opponent_id", "corner"], as_index=False)[num] \
                   .sum(min_count=1)
    totals["n_rounds"] = rounds.groupby(["fight_id", "fighter_id"]).size().values
    return rounds, totals


def build_all() -> dict:
    raw = load_raw()
    report: dict = {}
    events = build_events(raw)
    fighters = build_fighters(raw)
    fights = build_fights(raw, events, fighters, report)
    rounds, totals = build_stats(raw, fights, report)

    both = totals.groupby("fight_id").size()
    fights["has_stats"] = fights.fight_id.map(both).fillna(0).astype(int) == 2
    # A bout is usable as a training example only if it has a winner.
    fights["has_winner"] = fights.result.isin(["red", "blue"])

    PROCESSED.mkdir(parents=True, exist_ok=True)
    tables = {"events": events, "fighters": fighters, "fights": fights,
              "fight_stats": totals, "fight_stats_rounds": rounds}
    for name, df in tables.items():
        df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
    write_report(tables, report)
    return tables


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def write_report(t: dict, rep: dict) -> None:
    ev, fi, fx, fs = t["events"], t["fighters"], t["fights"], t["fight_stats"]
    used_fighters = set(fx.red_id) | set(fx.blue_id)
    res_counts = fx.result.value_counts().to_dict()
    no_stats = fx[~fx.has_stats]
    lines = [
        "# Data report (Step 1: ingest + clean)", "",
        "Generated by `python -m src.clean`. Source: Greco1899/scrape_ufc_stats CSVs.", "",
        "## Coverage",
        f"- Events: **{len(ev):,}** ({ev.date.min():%b %d, %Y} to {ev.date.max():%b %d, %Y})",
        f"- Bouts (after cleaning): **{len(fx):,}** ({fx.date.min():%b %d, %Y} to {fx.date.max():%b %d, %Y})",
        f"- Fighters with a profile: **{len(fi):,}**; fighters who appear in at least one bout: **{len(used_fighters):,}**",
        f"- Fighter-bout stat rows: **{len(fs):,}** (round-level rows: {len(t['fight_stats_rounds']):,})", "",
        "## Rows removed from the bout table",
        f"- Raw result rows: {rep['raw_result_rows']:,}",
        f"- Same fight listed twice under an old and a new event name: **{rep['dropped_duplicate_listing']}** removed (kept one copy)",
        f"- Event missing from the event list, so no date: **{rep['dropped_no_event_date']}** removed "
        f"({', '.join(rep['dropped_no_event_date_list'])})",
        f"- Recent bout whose fighter isn't in the fighter list yet (left out until the profile appears): "
        f"**{len(rep.get('dropped_fighter_not_listed_yet', []))}** "
        f"({', '.join(rep.get('dropped_fighter_not_listed_yet', [])) or 'none'})", "",
        "## Kept in the bout table but excluded from training labels",
        f"- Draws: **{res_counts.get('draw', 0)}**; no contests: **{res_counts.get('nc', 0)}** "
        "(kept so that fight counts, layoffs and Elo history stay correct; they just have no winner to predict)",
        f"- Bouts with a winner: **{int(fx.has_winner.sum()):,}**", "",
        "## Missing per-fight statistics",
        f"- Bouts without round-by-round stats: **{len(no_stats)}** "
        f"(all from {no_stats.date.min():%Y} to {no_stats.date.max():%Y}). Empty stat rows in the raw file: {rep['stat_rows_empty']}.",
        f"- Stats that could not be tied to one bout (same names twice on one card): {rep['stats_ambiguous_bouts']}",
        f"- Stat rows whose fighter name isn't in the bout name: {rep['stat_rows_name_not_in_bout']}",
        f"- Rounds with control time missing ('--'): {rep['stat_rounds_ctrl_missing']}", "",
        "## Fighter identity",
        f"- Names shared by two different fighters: {', '.join(rep['duplicate_names'])}",
        f"- How those bouts were assigned: {rep['duplicate_name_bouts_resolved']}",
        f"- Missing tale-of-the-tape: height {fi.height_in.isna().mean():.0%}, reach {fi.reach_in.isna().mean():.0%}, "
        f"DOB {fi.dob.isna().mean():.0%}, stance {fi.stance.isna().mean():.0%} (all fighters); among fighters "
        f"active since 2015: reach {fi[fi.fighter_id.isin(set(fx[fx.date >= '2015'].red_id) | set(fx[fx.date >= '2015'].blue_id))].reach_in.isna().mean():.0%}", "",
        "## Method of victory (bouts with a winner)",
        *[f"- {k}: {v:,}" for k, v in fx[fx.has_winner].method.value_counts().items()], "",
        "## Red corner win rate (why we must remove corner bias)",
        f"- Red (first-listed) fighter won {(fx.result == 'red').sum() / fx.has_winner.sum():.1%} of bouts with a winner.",
        f"- Before {(first_blue := fx[fx.result == 'blue'].date.min()):%b %d, %Y} the first-listed fighter won "
        f"{(fx[fx.has_winner & (fx.date < first_blue)].result == 'red').mean():.0%} of bouts: in that era ufcstats lists "
        "the **winner first**, so 'red' there is not a real corner. Since then: "
        f"{(fx[fx.has_winner & (fx.date >= first_blue)].result == 'red').mean():.1%}.",
        "- So bout order must never reach the model as information; Step 3 swaps corners to remove it.", "",
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    build_all()
