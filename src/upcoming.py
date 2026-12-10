"""The next UFC card: who fights whom, and the current betting odds.

Usage:  python -m src.upcoming [--refresh]      (prints the card and writes reports/upcoming_matching.md)

Sources, each fetched at most once every CACHE_HOURS and cached in data/raw/upcoming/:
- Wikipedia (text under CC BY-SA 4.0), read through the official MediaWiki API with an
  identifying User-Agent: "List of UFC events" gives the next scheduled event, and that
  event's page gives the fight card (order, weight class, champion markers).
- BestFightOdds front page (robots.txt allows it): current moneyline prices from several
  sportsbooks. We keep the median price per fighter. Analysis only, not betting advice.
The spec's first choices (ufcscraper, or ufcstats.com's upcoming page) both need
ufcstats.com, which now answers scripts with a bot check that we do not try to get around.

Card names are then matched to ufcstats fighter IDs. Like the historical odds, this is a
place where we must match by name; every decision goes to reports/upcoming_matching.md,
and data/reference/upcoming_overrides.csv (columns: name, fighter_id - or "new") wins over
the automatic choice. A fighter with no UFC record is a debutant and gets id "new-<name>".
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from .config import PROCESSED, RAW, REFERENCE, REPORTS, USER_AGENT
from .odds import implied_prob, name_key, name_sim

RAW_UP = RAW / "upcoming"
CACHE_HOURS = 6
WIKI_API = "https://en.wikipedia.org/w/api.php"
BFO_URL = "https://www.bestfightodds.com/"
MATCH_SIM = 0.90          # a card name must be at least this similar to a ufcstats name ...
ACTIVE_YEARS = 5          # ... and that fighter must have fought within this many years
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], start=1)}
US_STATES = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
             "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
             "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
             "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
             "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
             "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
             "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
             "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
             "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
             "Wisconsin": "WI", "Wyoming": "WY", "District of Columbia": "DC"}


# --------------------------------------------------------------------------
# Polite, cached fetching
# --------------------------------------------------------------------------
FETCH_LOG = RAW_UP / "_fetched.json"                 # when each cached page was downloaded (UTC)


def fetched_at(cache_name: str) -> dt.datetime | None:
    log = json.loads(FETCH_LOG.read_text()) if FETCH_LOG.exists() else {}
    return dt.datetime.fromisoformat(log[cache_name]) if cache_name in log else None


def _get(url: str, cache_name: str, refresh: bool = False, params: dict | None = None) -> str:
    RAW_UP.mkdir(parents=True, exist_ok=True)
    path = RAW_UP / cache_name
    when = fetched_at(cache_name)
    fresh = when is not None and (dt.datetime.now(dt.timezone.utc) - when).total_seconds() < CACHE_HOURS * 3600
    if path.exists() and fresh and not refresh:
        return path.read_text(encoding="utf-8")
    r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    path.write_text(r.text, encoding="utf-8")
    log = json.loads(FETCH_LOG.read_text()) if FETCH_LOG.exists() else {}
    log[cache_name] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    FETCH_LOG.write_text(json.dumps(log, indent=1))
    time.sleep(1.0)                                   # never more than one request a second
    return r.text


def wiki_page(title: str, refresh: bool = False) -> tuple[str, str]:
    """(resolved title, wikitext) of a Wikipedia page."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", title)[:80]
    txt = _get(WIKI_API, f"wiki_{safe}.json", refresh, params={
        "action": "parse", "page": title, "prop": "wikitext", "format": "json", "formatversion": "2", "redirects": "1"})
    d = json.loads(txt)["parse"]
    return d["title"], d["wikitext"]


# --------------------------------------------------------------------------
# Wikitext helpers
# --------------------------------------------------------------------------
def strip_refs(s: str) -> str:
    return re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", s, flags=re.S)


def plain(s: str) -> str:
    """'[[Diego Lopes (fighter)|Diego Lopes]] (c)' -> 'Diego Lopes (c)'; drops templates and markup."""
    s = strip_refs(s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"'{2,}", "", s)
    return re.sub(r"\s+", " ", s).strip()


def link_target(s: str) -> str | None:
    m = re.search(r"\[\[([^\]|]+)", s)
    return m.group(1).strip() if m else None


def wiki_date(s: str) -> dt.date | None:
    """'{{dts|2027|Mar|6}}' or '{{start date|2026|12|12}}' -> date."""
    m = re.search(r"\{\{\s*(?:dts|start date)\s*\|\s*(\d{4})\s*\|\s*([A-Za-z]+|\d{1,2})\s*\|\s*(\d{1,2})", s, re.I)
    if not m:
        return None
    y, mo, d = m.groups()
    mo = int(mo) if mo.isdigit() else MONTHS.get(mo[:3].lower())
    return dt.date(int(y), mo, int(d)) if mo else None


def short_location(loc: str) -> str:
    """'Las Vegas, Nevada, U.S.' -> 'Las Vegas, NV'; 'Toronto, Ontario, Canada' -> 'Toronto, Canada'."""
    parts = [p.strip() for p in plain(loc).split(",") if p.strip()]
    if len(parts) >= 2 and parts[-1] in ("U.S.", "US", "USA", "United States") and parts[-2] in US_STATES:
        return f"{', '.join(parts[:-2])}, {US_STATES[parts[-2]]}"
    if len(parts) >= 3:
        return f"{parts[0]}, {parts[-1]}"
    return ", ".join(parts)


# --------------------------------------------------------------------------
# Wikipedia: the list of scheduled events, and one event's card
# --------------------------------------------------------------------------
def _table_rows(wikitext: str, marker: str, ncols: int) -> list[list[str]]:
    """Cells of each row of the wikitable that starts at `marker`, with rowspan cells repeated."""
    i = wikitext.find(marker)
    if i < 0:
        return []
    body = strip_refs(wikitext[i:])                  # references can hold '|' and span lines
    body = body[: body.find("\n|}")]
    rows, carry = [], {}
    for row in body.split("\n|-")[1:]:
        cells = [ln[1:] for ln in row.strip().split("\n") if ln.startswith("|") and not ln.startswith(("|-", "|}"))]
        full, k = [], 0
        for col in range(ncols):
            if carry.get(col, (None, 0))[1] > 0:
                v, n = carry[col]; carry[col] = (v, n - 1); full.append(v); continue
            if k >= len(cells):
                full.append(""); continue
            c = cells[k]; k += 1
            m = re.match(r"\s*rowspan\s*=\s*\"?(\d+)\"?\s*\|(.*)", c)
            if m:
                c = m.group(2); carry[col] = (c, int(m.group(1)) - 1)
            full.append(c)
        rows.append(full)
    return rows


def parse_scheduled(wikitext: str) -> list[dict]:
    """Rows of the 'Scheduled events' table: name, page, date, venue, location (oldest first)."""
    events = []
    for full in _table_rows(wikitext, "Scheduled events", 5):     # Event | Date | Venue | Location | Ref.
        date = wiki_date(full[1])
        if date:
            events.append({"name": plain(full[0]), "page": link_target(full[0]), "date": date,
                           "venue": plain(full[2]), "location": plain(full[3])})
    return sorted(events, key=lambda e: e["date"])


def parse_past(wikitext: str) -> list[dict]:
    """Rows of the 'Past events' table (completed events): name, page and date, newest first."""
    events = []
    for full in _table_rows(wikitext, 'id="Past events"', 7):     # # | Event | Date | Venue | Location | Att. | Ref.
        date = wiki_date(full[2])
        if date:
            events.append({"name": plain(full[1]), "page": link_target(full[1]), "date": date})
    return sorted(events, key=lambda e: e["date"], reverse=True)


def card_division(weight_class: str) -> str:
    """'Catchweight (165 lbs)' -> 'Catch Weight' (the ufcstats name); others unchanged."""
    w = re.sub(r"\s*\(.*?\)", "", plain(weight_class)).strip()
    return "Catch Weight" if w.lower().replace(" ", "").startswith("catchweight") else w


UNANNOUNCED = {"", "TBA", "TBD", "TBC", "OPPONENT TBA", "OPPONENT TBD"}
SECTIONS = [("early preliminary", "Early prelim"), ("preliminary", "Prelim"), ("main card", "Main card")]


def parse_card(wikitext: str) -> tuple[dict, list[dict]]:
    """The event page's infobox (name, date, venue, city) and its bouts in card order."""
    info = {}
    m = re.search(r"\{\{Infobox MMA event(.*?)\n\}\}", wikitext, re.S)
    if m:
        for line in m.group(1).split("\n|"):
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip().lower()] = v.strip()
    event = {"name": plain(info.get("name", "")), "date": wiki_date(info.get("date", "")),
             "venue": plain(info.get("venue", "")), "city": plain(info.get("city", ""))}
    i = wikitext.find("Fight card")
    bouts, section, n_main = [], "Main card", 0
    for tm in re.finditer(r"\{\{MMAevent (card|bout)\s*\|(.*?)\n?\}\}", wikitext[i:], re.S):
        kind, inner = tm.groups()
        if kind == "card":
            label = inner.split("|")[0].lower()
            section = next(s for key, s in SECTIONS if key in label) if any(k in label for k, _ in SECTIONS) else "Prelim"
            continue
        f = [x.strip() for x in (inner.split("\n|") if "\n|" in inner else inner.split("|"))]
        f += [""] * (8 - len(f))
        weight, red, blue, notes = f[0], f[1], f[3], f[7]
        if any(plain(x).strip().upper().rstrip(".") in UNANNOUNCED for x in (red, blue)):
            continue                                  # opponent not announced yet: nothing to score
        champ = bool(re.search(r"\((?:c|ic)\)", plain(red) + plain(blue)))
        if section == "Main card":
            n_main += 1
            slot = "Main event" if n_main == 1 else "Co-main" if n_main == 2 else "Main card"
        else:
            slot = section
        clean = lambda s: re.sub(r"\s*\((?:c|ic)\)\s*", " ", plain(s)).strip()
        # A title bout, as ufcstats counts them: a champion defends, or the note says championship.
        # The symbolic "BMF" belt is not counted (ufcstats lists those bouts as ordinary ones).
        text = (plain(weight) + " " + plain(notes)).lower()
        is_title = (champ or "championship" in text) and "bmf" not in text
        bouts.append({"slot": slot, "weight_class": plain(weight), "red_name": clean(red), "blue_name": clean(blue),
                      "title_holder": champ, "is_title": is_title,
                      "rounds": 5 if slot == "Main event" or is_title else 3, "note": plain(notes)})
    return event, bouts


# --------------------------------------------------------------------------
# BestFightOdds: current moneyline prices
# --------------------------------------------------------------------------
def bfo_date(text: str, near: dt.date) -> dt.date | None:
    """'December 13th' (no year on the page) -> the date with that day and month closest to `near`."""
    m = re.match(r"\s*([A-Za-z]+)\s+(\d{1,2})", text)
    if not m or m.group(1)[:3].lower() not in MONTHS:
        return None
    mo, d = MONTHS[m.group(1)[:3].lower()], int(m.group(2))
    return min((dt.date(y, mo, d) for y in (near.year - 1, near.year, near.year + 1)), key=lambda x: abs(x - near))


def parse_bfo(html: str, event_date: dt.date) -> list[dict]:
    """Moneyline prices for UFC bouts listed within a day of event_date: one dict per matchup
    with both fighters' names and, for each, the prices quoted by different sportsbooks.

    BestFightOdds can split one event over two blocks (prelims under the local date, the
    main card under the next day), so every UFC block within a day is read."""
    mus: dict[str, dict] = {}
    for b in re.split(r'<div class="table-outer-wrapper">', html):
        h1 = re.search(r"<h1>([^<]+)</h1>", b)
        date = re.search(r'class="table-header-date">([^<]+)<', b)
        if not (h1 and date and "UFC" in h1.group(1)):
            continue
        d = bfo_date(date.group(1), event_date)
        if d is None or abs((d - event_date).days) > 1:
            continue
        t = b.find('<table class="odds-table">')
        body = b[b.find("<tbody>", t):] if t >= 0 else ""
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body, flags=re.S):
            name = re.search(r'class="t-b-fcc">([^<]+)<', row)
            prices = re.findall(r'class="but-sg" data-li="\[(\d+),(\d),(\d+)\]"><span[^>]*>([+-]\d+)<', row)
            if not (name and prices):
                continue
            mu = prices[0][2]
            mus.setdefault(mu, {"event": h1.group(1).replace(" Odds", "").strip(), "names": [], "prices": []})
            mus[mu]["names"].append(name.group(1).strip())
            mus[mu]["prices"].append({int(bk): int(p) for bk, _, _, p in prices})
    return [v for v in mus.values() if len(v["names"]) == 2]


def consensus(prices_a: dict, prices_b: dict) -> tuple[int | None, int | None, int]:
    """Median price per side across the books that quote both sides -> (american_a, american_b, n_books)."""
    books = sorted(set(prices_a) & set(prices_b))
    if not books:
        return None, None, 0
    pa = float(np.median(implied_prob([prices_a[k] for k in books])))
    pb = float(np.median(implied_prob([prices_b[k] for k in books])))
    to_am = lambda p: int(round(-100 * p / (1 - p))) if p > 0.5 else int(round(100 * (1 - p) / p))
    return to_am(pa), to_am(pb), len(books)


def attach_odds(bouts: list[dict], matchups: list[dict]) -> None:
    """Give each card bout the consensus odds, turned to face the card's red corner."""
    for bt in bouts:
        bt["odds_red"] = bt["odds_blue"] = None; bt["odds_books"] = 0
        r, b = name_key(bt["red_name"]), name_key(bt["blue_name"])
        best = None
        for m in matchups:
            n0, n1 = name_key(m["names"][0]), name_key(m["names"][1])
            for flip, pair in ((False, (name_sim(r, n0), name_sim(b, n1))), (True, (name_sim(r, n1), name_sim(b, n0)))):
                if min(pair) >= 0.75 or (max(pair) >= 0.95 and min(pair) >= 0.5):
                    if best is None or sum(pair) > best[0]:
                        best = (sum(pair), m, flip)
        if best:
            _, m, flip = best
            pr, pb = (m["prices"][1], m["prices"][0]) if flip else (m["prices"][0], m["prices"][1])
            bt["odds_red"], bt["odds_blue"], bt["odds_books"] = consensus(pr, pb)


# --------------------------------------------------------------------------
# Card names -> ufcstats fighter IDs
# --------------------------------------------------------------------------
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def slug(name: str) -> str:
    return "new-" + name_key(name).replace(" ", "-")


def reordered(ta: list[str], tb: list[str]) -> bool:
    """The same name with the family name in another place: 'Park Jun-yong' = 'JunYong Park'.
    One part is shared, and the other parts spell the same thing once the spaces are removed."""
    for t in set(ta) & set(tb):
        ra, rb = "".join(x for x in ta if x != t), "".join(x for x in tb if x != t)
        if len(t) >= 2 and len(ra) >= 3 and ra == rb:
            return True
    return False


def same_person(a: str, b: str) -> bool:
    """Same surname, and first names equal or one a short form of the other
    ('Chris Ewert' = 'Christopher Ewert'), or the same parts in another order
    ('Park Jun-yong' = 'JunYong Park'); suffixes like 'Jr.' are ignored."""
    ta = [t for t in name_key(a).split() if t not in SUFFIXES]
    tb = [t for t in name_key(b).split() if t not in SUFFIXES]
    if len(ta) < 2 or len(tb) < 2:
        return False
    if reordered(ta, tb):
        return True
    if ta[-1] != tb[-1]:
        return False
    fa, fb = ta[0], tb[0]
    return fa == fb or (min(len(fa), len(fb)) >= 3 and (fa.startswith(fb) or fb.startswith(fa)))


def candidates(card_name: str, names: dict[str, set]) -> list[tuple[float, str, bool]]:
    """ufcstats fighters whose name is close: (similarity, fighter_id, same_person), best first."""
    k = name_key(card_name)
    out = []
    for fid, ns in names.items():
        sim = max(name_sim(k, n) for n in ns)
        sp = any(same_person(card_name, n) for n in ns)
        if sim >= 0.6 or sp:
            out.append((sim, fid, sp))
    return sorted(out, reverse=True)


def last_fights(fights: pd.DataFrame) -> pd.Series:
    """Date of each fighter's most recent bout in the fight table."""
    return pd.concat([fights[["red_id", "date"]].set_axis(["fighter_id", "date"], axis=1),
                      fights[["blue_id", "date"]].set_axis(["fighter_id", "date"], axis=1)]).groupby("fighter_id").date.max()


def match_fighters(bouts: list[dict], event_date: dt.date, fights: pd.DataFrame | None = None,
                   fighters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Give every card name a ufcstats fighter_id (or a debut id) and record why.

    A candidate must have a similar name (>= MATCH_SIM) or pass same_person(). Among
    candidates we prefer, in order: fighters with a UFC bout in the last ACTIVE_YEARS,
    then ufcstats profiles with no UFC bouts yet (signed debutants), then anyone older;
    then a fighter whose last bout was in this bout's weight class (two Bruno Silvas: one
    flyweight, one middleweight); then the higher similarity, then the most recent fight. The fight and fighter tables
    default to the processed files (src/backfill.py passes them in, to match past results).
    """
    fighters = (pd.read_parquet(PROCESSED / "fighters.parquet") if fighters is None else fighters).set_index("fighter_id")
    fights = pd.read_parquet(PROCESSED / "fights.parquet") if fights is None else fights
    last = last_fights(fights)
    last_div = pd.concat([fights[["date", "bout_seq", "red_id", "division"]].set_axis(["date", "bout_seq", "fighter_id", "division"], axis=1),
                          fights[["date", "bout_seq", "blue_id", "division"]].set_axis(["date", "bout_seq", "fighter_id", "division"], axis=1)]) \
        .sort_values(["date", "bout_seq"]).groupby("fighter_id").division.last()
    names: dict[str, set] = {}
    for fid, f in fighters.iterrows():
        names[fid] = {name_key(n) for n in (f["name"], f["alt_name"]) if isinstance(n, str) and n}
    for f in fights.itertuples():
        names.setdefault(f.red_id, set()).add(name_key(f.red_name))
        names.setdefault(f.blue_id, set()).add(name_key(f.blue_name))
    names = {k: v for k, v in names.items() if v}
    over = {}
    path = REFERENCE / "upcoming_overrides.csv"
    if path.exists():
        over = dict(pd.read_csv(path, dtype=str).set_index("name").fighter_id)
    cutoff = pd.Timestamp(event_date) - pd.DateOffset(years=ACTIVE_YEARS)

    def tier(fid):
        if fid in last.index:
            return 0 if last[fid] >= cutoff else 2
        return 1                                   # profile only: no UFC bout yet

    rows = []
    for bt in bouts:
        div = card_division(bt.get("weight_class", ""))
        other_div = lambda fid: int(div in last_div.values and fid in last_div.index and last_div[fid] != div)
        for corner in ("red", "blue"):
            nm = bt[f"{corner}_name"]
            cands = candidates(nm, names)
            good = [(s, fid, sp) for s, fid, sp in cands if s >= MATCH_SIM or sp]
            if nm in over:
                fid = slug(nm) if over[nm] == "new" else over[nm]
                why = "override file"
            elif good:
                best = min(good, key=lambda c: (tier(c[1]), other_div(c[1]), -round(c[0], 2),
                                                -(last[c[1]].value if c[1] in last.index else 0)))
                fid = best[1]
                n_alt = sum(1 for c in good if c[1] != fid)
                why = {0: "matched", 1: "matched a ufcstats profile with no UFC bouts yet (debut)",
                       2: f"matched, but last UFC bout was over {ACTIVE_YEARS} years ago - check"}[tier(fid)]
                if not best[0] >= MATCH_SIM:
                    why += " (by name rule: short form of the first name, or name parts in another order)"
                if n_alt:
                    why += f"; {n_alt} other similar name(s) passed over"
            else:
                fid, why = slug(nm), "no ufcstats fighter with this name -> UFC debut, no profile"
            known = fid in fighters.index
            sim = max((s for s, f_, _ in cands if f_ == fid), default=None)
            other = next(((s, f_) for s, f_, _ in cands if f_ != fid), None)
            rows.append({"bout": len(rows) // 2, "corner": corner, "card_name": nm, "fighter_id": fid, "decision": why,
                         "ufcstats_name": fighters.loc[fid, "name"] if known else None,
                         "similarity": None if sim is None else round(sim, 3),
                         "last_fight": last[fid].date() if fid in last.index else None,
                         "closest_other": f"{fighters.loc[other[1], 'name'] if other[1] in fighters.index else other[1]} "
                                          f"({other[0]:.2f})" if other else ""})
            bt[f"{corner}_id"] = fid
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Everything together
# --------------------------------------------------------------------------
def get_card(refresh: bool = False, today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    _, lst = wiki_page("List of UFC events", refresh)
    events = [e for e in parse_scheduled(lst) if e["date"] >= today]
    if not events:
        raise RuntimeError("No scheduled UFC event found on Wikipedia.")
    nxt = events[0]
    title, page = wiki_page(nxt["page"] or nxt["name"], refresh)
    info, bouts = parse_card(page)
    if not bouts:
        raise RuntimeError(f"No fight card found on the Wikipedia page '{title}'.")
    date = info["date"] or nxt["date"]
    try:
        html = _get(BFO_URL, "bestfightodds_front.html", refresh)
        matchups, odds_error = parse_bfo(html, date), None
    except requests.RequestException as e:     # site down, or refusing this server: carry on without prices
        matchups, odds_error = [], f"{type(e).__name__}: {e}"[:200]
        print(f"   ! no odds this run ({odds_error})")
    attach_odds(bouts, matchups)
    matching = match_fighters(bouts, date)
    fetched = fetched_at("bestfightodds_front.html") if odds_error is None else None
    card = {"event": {"name": info["name"] or nxt["name"], "date": date, "venue": info["venue"] or nxt["venue"],
                      "location": short_location(nxt["location"] or info["city"])},
            "bouts": bouts, "matching": matching,
            "upcoming_events": [{"name": e["name"], "date": e["date"].isoformat(), "location": short_location(e["location"])}
                                for e in events[:4]],
            "sources": {"card": f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                        "card_license": "Wikipedia text, CC BY-SA 4.0",
                        "odds": "BestFightOdds (median of the sportsbooks quoting both fighters)",
                        "odds_fetched_at": fetched.isoformat(timespec="seconds") if fetched else None,
                        "odds_error": odds_error,
                        "odds_matchups_found": len(matchups)},
            "past_events": [{"name": e["name"], "date": e["date"].isoformat()} for e in parse_past(lst)[:12]]}
    write_report(card)
    return card


def write_report(card: dict) -> None:
    e, m = card["event"], card["matching"]
    L = ["# Upcoming card matching", "", "Generated by `python -m src.upcoming` / `python -m src.export`.", "",
         f"Event: **{e['name']}**, {e['date']}, {e['venue']}, {e['location']}. Card from {card['sources']['card']}.",
         f"Odds: {card['sources']['odds']}, fetched {card['sources']['odds_fetched_at'] or 'never (' + str(card['sources']['odds_error']) + ')'}; "
         f"{sum(1 for b in card['bouts'] if b['odds_red'] is not None)} of {len(card['bouts'])} bouts have prices. "
         "Analysis only, not betting advice.", "",
         f"Rule: a card name matches a ufcstats fighter if the names are at least {MATCH_SIM} similar, or the surname is "
         "the same and one first name is a short form of the other (Chris / Christopher; 'Jr.' ignored), or the same "
         "name parts come in another order (Park Jun-yong / JunYong Park). Preferred: "
         f"fighters with a UFC bout in the last {ACTIVE_YEARS} years, then ufcstats profiles with no UFC bouts yet, "
         "then a fighter whose last bout was in the same weight class. "
         "No match at all means a UFC debut with no profile. "
         "Fix any row with `data/reference/upcoming_overrides.csv` (columns: name, fighter_id - or 'new').", "",
         "| Bout | Corner | Card name | Decision | ufcstats id | ufcstats name | Similarity | Last UFC bout | Next-closest name |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in m.itertuples():
        sim = "" if r.similarity is None or r.similarity != r.similarity else r.similarity
        L.append(f"| {r.bout + 1} | {r.corner} | {r.card_name} | {r.decision} | {r.fighter_id} | {r.ufcstats_name or ''} | "
                 f"{sim} | {r.last_fight or ''} | {r.closest_other} |")
    (REPORTS / "upcoming_matching.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and fetch again")
    card = get_card(refresh=ap.parse_args().refresh)
    print(f"{card['event']}")
    for b in card["bouts"]:
        print(f"  {b['slot']:12s} {b['rounds']}R {b['weight_class']:22s} {b['red_name']:24s} ({b['red_id']}) vs "
              f"{b['blue_name']:24s} ({b['blue_id']})  odds {b['odds_red']}/{b['odds_blue']} [{b['odds_books']} books]")


if __name__ == "__main__":
    main()
