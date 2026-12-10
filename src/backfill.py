"""Backup results: fill in completed events the ufcstats data doesn't have yet, from Wikipedia.

Usage:  python -m src.backfill [--refresh]      (run after src.clean, before src.elo)

The ufcstats CSV snapshot can stop updating (it did after 22 November 2026). Without this step,
every rating and record would freeze on that date. For each completed event that is newer
than the last ufcstats event, this step reads the event's Wikipedia page (its "Results"
section: winner, loser, method, round, time), matches the names to ufcstats fighter IDs with
the same rules as the upcoming card (src/upcoming.py, decisions in reports/backfill.md), and
adds the bouts to data/processed/fights.parquet as bouts WITHOUT detailed stats.

What that means for the model: a bout without stats already exists in the history (many
1990s bouts have none). It counts for Elo, the win-loss record, streaks, finishes, days since
the last fight and the number of UFC fights, and adds nothing to any striking, takedown or
control rate (those are per-minute rates over bouts that have stats): career and recent-form
rates are unchanged. The last-3 and last-5 windows count bouts, so there it takes a slot and
the rate rests on one fewer bout with stats until ufcstats catches up. So ratings and records
stay current while the detailed numbers wait for ufcstats.

Rules:
- Only events after the last ufcstats event, and at least BACKFILL_DELAY_DAYS old (results
  pages are finished by then), at most MAX_EVENTS of them.
- An event is used only if every bout on its results table has a result. Otherwise it waits
  for the next run (and the dashboard keeps listing it as missing).
- Rows added here have fight ids starting "wiki-". When ufcstats catches up, those events are
  newer than nothing any more and are simply not added again: the ufcstats rows replace them.
- Fighters with no ufcstats profile get the same debut id the card uses ("new-<name>") and an
  empty profile, so their next fight sees this one.
- If Wikipedia can't be reached, nothing is added and the run carries on.

Wikipedia text is under CC BY-SA 4.0. Pages are fetched through the official API, cached for
6 hours, at most one request a second (see src/upcoming.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import warnings
from urllib.parse import quote

import pandas as pd
import requests

from . import upcoming
from .config import PROCESSED, REPORTS, WEIGHT_LIMITS
from .upcoming import card_division, plain, strip_refs

PREFIX = "wiki-"                 # fight_id / event_id prefix of every row added here
NEW_PREFIX = "new-"              # fighter id prefix of fighters with no ufcstats profile
BACKFILL_DELAY_DAYS = 1          # an event is read from the day after it took place
MAX_EVENTS = 20                  # about five months of events; beyond that, wait for ufcstats
ROUND_SECONDS = 300


# --------------------------------------------------------------------------
# Reading one event's results
# --------------------------------------------------------------------------
def _fields(inner: str) -> list[str]:
    """Split a template's fields on '|', but not inside [[links]] or {{templates}}."""
    out, cur, depth, i = [], [], 0, 0
    while i < len(inner):
        two = inner[i:i + 2]
        if two in ("[[", "{{"):
            depth += 1; cur.append(two); i += 2; continue
        if two in ("]]", "}}"):
            depth = max(0, depth - 1); cur.append(two); i += 2; continue
        if inner[i] == "|" and depth == 0:
            out.append("".join(cur)); cur = []; i += 1; continue
        cur.append(inner[i]); i += 1
    out.append("".join(cur))
    return [f.strip() for f in out]


def unwrap(s: str) -> str:
    """'{{nowrap|TKO (punches)}}' -> 'TKO (punches)': keep the text of wrapper templates (plain() drops templates)."""
    return re.sub(r"\{\{\s*(?:nowrap|nobr|small)\s*\|([^{}]*)\}\}", r"\1", s, flags=re.I)


def outcome(relation: str, method: str) -> tuple[str | None, str | None]:
    """('def.', 'TKO (punches)') -> ('red', 'KO/TKO'): the first-listed fighter won.

    Returns the result in the fight table's terms (red = first listed, as Wikipedia lists the
    winner first) and the method group clean.py uses. (None, None) means no result yet."""
    rel = plain(relation).lower().strip().rstrip(".")
    m = plain(method).lower()
    if "no contest" in m or rel == "nc":
        return "nc", "Other"
    if m.startswith("draw") or rel == "draw":
        return "draw", "Decision"
    if rel not in ("def", "defeated"):
        return None, None                              # 'vs.': not fought yet
    if m.startswith(("ko", "tko", "technical knockout")):
        return "red", "KO/TKO"
    if m.startswith(("submission", "technical submission")):
        return "red", "Submission"
    if m.startswith("decision"):
        return "red", "Decision"
    if m.startswith(("dq", "disqualification")):
        return "red", "DQ"
    return "red", "Other"


def mmss(s: str) -> float | None:
    m = re.match(r"\s*(\d+):(\d{2})", plain(s))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def parse_results(wikitext: str) -> list[dict]:
    """The bouts of a completed event page's 'Results' section, in card order (main event first)."""
    i = wikitext.find("==Results==")
    if i < 0:
        return []
    seg = strip_refs(wikitext[i + len("==Results=="):])
    end = re.search(r"\n==[^=]", seg)
    seg = seg[:end.start()] if end else seg
    bouts = []
    for tm in re.finditer(r"\{\{MMAevent bout\s*\|(.*?)\n?\}\}(?=\{\{|\s*$|\n(?!\|))", seg, re.S):
        f = [unwrap(x) for x in _fields(tm.group(1))]
        f += [""] * (8 - len(f))
        weight, red, rel, blue, method, rnd, tme, notes = f[:8]
        if any(plain(x).strip().upper().rstrip(".") in upcoming.UNANNOUNCED for x in (red, blue)):
            continue
        result, group = outcome(rel, method)
        champ = bool(re.search(r"\((?:c|ic)\)", plain(red) + plain(blue)))
        clean = lambda s: re.sub(r"\s*\((?:c|ic)\)\s*", " ", plain(s)).strip()
        text = (plain(weight) + " " + plain(notes)).lower()
        rnd_n = int(m.group(1)) if (m := re.match(r"\s*(\d+)", plain(rnd))) else None
        bouts.append({"weight_class": plain(weight), "red_name": clean(red), "blue_name": clean(blue),
                      "result": result, "method": group, "method_raw": plain(method),
                      "finish_round": rnd_n, "finish_time_s": mmss(tme),
                      "is_title": (champ or "championship" in text) and "bmf" not in text})
    for k, b in enumerate(bouts):                       # five rounds: main event, title bouts, or a 4th/5th round
        b["rounds"] = 5 if k == 0 or b["is_title"] or (b["finish_round"] or 0) > 3 else 3
    return bouts


def complete(bouts: list[dict]) -> bool:
    """Every bout has a result, round and time: the results table is finished."""
    return bool(bouts) and all(b["result"] and b["finish_round"] and b["finish_time_s"] is not None for b in bouts)


# --------------------------------------------------------------------------
# Turning results into fight-table rows
# --------------------------------------------------------------------------
def fight_rows(event: dict, bouts: list[dict], url: str) -> list[dict]:
    """One fights.parquet row per bout (ids already matched), main event last like ufcstats."""
    date = pd.Timestamp(event["date"])
    rows = []
    for i, b in enumerate(bouts):
        div = card_division(b["weight_class"])
        winner = b["red_id"] if b["result"] == "red" else None
        secs = (b["finish_round"] - 1) * ROUND_SECONDS + b["finish_time_s"]
        rows.append({
            "fight_id": f"{PREFIX}{date:%Y%m%d}-{i + 1:02d}", "event_id": f"{PREFIX}{date:%Y%m%d}",
            "event_name": event["name"], "date": date, "bout_seq": len(bouts) - 1 - i,
            "red_id": b["red_id"], "blue_id": b["blue_id"], "red_name": b["red_name"], "blue_name": b["blue_name"],
            "division": div, "gender": "F" if div.startswith("Women") else "M", "is_title": bool(b["is_title"]),
            "is_tournament_final": False, "weight_class_raw": b["weight_class"],
            "rounds_scheduled": float(b["rounds"]),
            "time_format": "5 Rnd (5-5-5-5-5)" if b["rounds"] == 5 else "3 Rnd (5-5-5)",
            "result": b["result"], "winner_id": winner, "method": b["method"], "method_raw": b["method_raw"],
            "finish_round": int(b["finish_round"]), "finish_time_s": float(b["finish_time_s"]),
            "fight_seconds": float(secs), "referee": None, "details": "Result from Wikipedia (no detailed stats)",
            "fight_url": url, "has_stats": False, "has_winner": b["result"] in ("red", "blue")})
    return rows


def new_profiles(bouts: list[dict], known: set) -> list[dict]:
    """An empty profile for each fighter with no ufcstats profile (the usual estimates fill it in)."""
    out, seen = [], set()
    for b in bouts:
        for c in ("red", "blue"):
            fid = b[f"{c}_id"]
            if fid not in known and fid not in seen:
                seen.add(fid)
                lim = WEIGHT_LIMITS.get(card_division(b["weight_class"]).replace("Women's ", ""))
                out.append({"fighter_id": fid, "name": b[f"{c}_name"], "weight_lb": lim})
    return out


def _append(base: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return base.reset_index(drop=True)
    add = pd.DataFrame(rows).reindex(columns=base.columns)
    add = add.astype({c: t for c, t in base.dtypes.items() if t.kind in "fMb" or c == "bout_seq"})
    with warnings.catch_warnings():     # pandas 2.3 + numpy 2 warn inside concat when a column is all blank
        warnings.simplefilter("ignore", (DeprecationWarning, FutureWarning))
        return pd.concat([base, add], ignore_index=True)


# --------------------------------------------------------------------------
# Everything together
# --------------------------------------------------------------------------
def backfill(fights: pd.DataFrame, fighters: pd.DataFrame, refresh: bool = False,
             today: dt.date | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(fights, fighters, log) with the backup results added. Rows a previous run added are dropped first."""
    today = today or dt.date.today()
    base = fights[~fights.fight_id.str.startswith(PREFIX)]
    basef = fighters[~fighters.fighter_id.str.startswith(NEW_PREFIX)]
    stats_through = base.date.max().date()
    log = {"stats_through": str(stats_through), "checked_on": str(today), "added": [], "skipped": [], "error": None}
    rows, profiles = [], []
    try:
        _, lst = upcoming.wiki_page("List of UFC events", refresh)
        todo = [e for e in upcoming.parse_past(lst)
                if stats_through < e["date"] <= today - dt.timedelta(days=BACKFILL_DELAY_DAYS)]
        todo = sorted(todo, key=lambda e: e["date"])
        for e in todo[MAX_EVENTS:]:
            log["skipped"].append({"name": e["name"], "date": str(e["date"]), "why": f"more than {MAX_EVENTS} events behind"})
        for e in todo[:MAX_EVENTS]:
            title, page = upcoming.wiki_page(e["page"] or e["name"], refresh)
            bouts = parse_results(page)
            if not complete(bouts):
                log["skipped"].append({"name": e["name"], "date": str(e["date"]),
                                       "why": "results table not finished yet" if bouts else "no results table found"})
                continue
            matching = upcoming.match_fighters(bouts, e["date"], fights=base, fighters=basef)
            same = [b for b in bouts if b["red_id"] == b["blue_id"]]
            if same:
                log["skipped"].append({"name": e["name"], "date": str(e["date"]),
                                       "why": f"both names matched one fighter ({same[0]['red_name']} / {same[0]['blue_name']})"})
                continue
            url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            rows += fight_rows(e, bouts, url)
            profiles += new_profiles(bouts, set(basef.fighter_id) | {p["fighter_id"] for p in profiles})
            log["added"].append({"name": e["name"], "date": str(e["date"]), "url": url, "bouts": bouts,
                                 "matching": matching.to_dict("records")})
    except requests.RequestException as err:           # Wikipedia unreachable: carry on with what we have
        log["error"] = f"{type(err).__name__}: {err}"[:200]
        rows, profiles, log["added"] = [], [], []
    out = _append(base, rows).sort_values(["date", "bout_seq"], kind="stable").reset_index(drop=True)
    return out, _append(basef, profiles), log


def write_report(log: dict) -> None:
    L = ["# Backup results from Wikipedia", "", "Generated by `python -m src.backfill`.", "",
         f"Detailed fight data (ufcstats) runs through **{log['stats_through']}**. Checked on {log['checked_on']}.", "",
         "Completed events after that date are read from their Wikipedia page's Results section and added as bouts "
         "without detailed stats: they update Elo ratings, records, streaks and finishes, not striking or takedown "
         "rates. Names are matched to ufcstats IDs with the upcoming-card rules (see reports/upcoming_matching.md); "
         "`data/reference/upcoming_overrides.csv` can overrule any match.", ""]
    if log["error"]:
        L += [f"**Wikipedia could not be reached** ({log['error']}): no backup results this run.", ""]
    if not log["added"] and not log["skipped"] and not log["error"]:
        L += ["Nothing to add: the ufcstats data is up to date.", ""]
    for e in log["added"]:
        L += [f"## {e['name']} ({e['date']})", "", f"Source: {e['url']}", "",
              "| Winner (or first listed) | | Opponent | Method | Round | Time |", "|---|---|---|---|---|---|"]
        for b in e["bouts"]:
            rel = {"red": "def.", "draw": "draw", "nc": "no contest"}[b["result"]]
            t = b["finish_time_s"]
            L.append(f"| {b['red_name']} | {rel} | {b['blue_name']} | {b['method_raw']} | {b['finish_round']} | "
                     f"{int(t // 60)}:{int(t % 60):02d} |")
        L += ["", "| Name on Wikipedia | Decision | ufcstats id | ufcstats name | Similarity |", "|---|---|---|---|---|"]
        for r in e["matching"]:
            sim = "" if r["similarity"] is None or r["similarity"] != r["similarity"] else r["similarity"]
            L.append(f"| {r['card_name']} | {r['decision']} | {r['fighter_id']} | {r['ufcstats_name'] or ''} | {sim} |")
        L.append("")
    if log["skipped"]:
        L += ["## Not added this run", "", "| Event | Date | Why |", "|---|---|---|"]
        L += [f"| {s['name']} | {s['date']} | {s['why']} |" for s in log["skipped"]]
    (REPORTS / "backfill.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="fetch the Wikipedia pages again, ignoring the cache")
    args = ap.parse_args(argv)
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    fighters = pd.read_parquet(PROCESSED / "fighters.parquet")
    fights, fighters, log = backfill(fights, fighters, refresh=args.refresh)
    fights.to_parquet(PROCESSED / "fights.parquet", index=False)
    fighters.to_parquet(PROCESSED / "fighters.parquet", index=False)
    write_report(log)
    n = sum(len(e["bouts"]) for e in log["added"])
    print(f"Backup results: {len(log['added'])} event(s), {n} bouts added after {log['stats_through']}"
          + (f"; {len(log['skipped'])} event(s) waiting" if log["skipped"] else "")
          + (f"; Wikipedia unreachable ({log['error']})" if log["error"] else "") + ".")


if __name__ == "__main__":
    main()
