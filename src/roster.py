"""Every UFC fighter, past and present, for the dashboard's Fighters page -> web/data/fighters.json.

Usage:  python -m src.roster [--refresh]      (--refresh ignores the 6-hour page cache)

Where each part comes from:
- Fighters, records and career numbers: every fighter with a UFC bout in the fight table (ufcstats.com,
  plus the Wikipedia backup results, see src/backfill.py), computed here from the same tables as the
  model. Ratings: the Elo replay (src/elo.py).
- Who is on the roster now, and the champions: Wikipedia's "List of current UFC fighters", read through
  the MediaWiki API. Names are matched to ufcstats IDs like the card's (src/upcoming.py).
- Photos: the lead image of each fighter's Wikipedia article, only when it is freely licensed (Wikimedia
  Commons), with its author and licence. Former fighters are looked up only if they had at least
  PAST_MIN_FIGHTS UFC bouts, and an article only counts if its short description says "martial artist".
  Lookups are kept in data/photo_cache.json and re-checked after PHOTO_RECHECK_DAYS, so a weekly run
  asks Wikipedia only about new names.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
import time

import requests

import numpy as np
import pandas as pd

from . import upcoming
from .config import DATA, PROCESSED, REPORTS, WEB
from .odds import name_key

ROSTER_PAGE = "List of current UFC fighters"
PHOTO_CACHE = DATA / "photo_cache.json"
OUT = WEB / "data" / "fighters.json"
PAST_MIN_FIGHTS = 5           # former fighters with fewer UFC bouts are not looked up on Wikipedia
PHOTO_RECHECK_DAYS = 90
THUMB_PX = 480
BATCH = 50                    # titles per MediaWiki API request (its limit)
MEN = ["Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight", "Lightweight", "Featherweight",
       "Bantamweight", "Flyweight"]
DIVISIONS = MEN + ["Women's Bantamweight", "Women's Flyweight", "Women's Strawweight", "Women's Featherweight"]


# --------------------------------------------------------------------------
# Wikipedia: roster and champions
# --------------------------------------------------------------------------
def division_name(s: str) -> str:
    """'Light heavyweights (205 lb, 93 kg)' / 'Light heavyweight (MMA)' -> 'Light Heavyweight'."""
    s = re.sub(r"\(.*?\)|<!--.*?-->", "", s).strip()
    s = re.sub(r"s$", "", s.strip())
    return " ".join(w[:1].upper() + w[1:] for w in s.split())


def _cell(c: str) -> str:
    """A table cell without its leading 'style=...|' attributes."""
    while True:
        m = re.match(r'\s*(?:style|rowspan|colspan|align|class|width)\s*=[^|\[\]{}]*\|(?!\|)', c)
        if not m:
            return c.strip()
        c = c[m.end():]


def parse_name(cell: str) -> tuple[str, str | None]:
    """A roster name cell -> (name, article title or None)."""
    c = _cell(cell)
    m = re.search(r"\{\{\s*sortname\s*\|([^{}]*)\}\}", c, re.I)
    if m:
        parts = [p.strip() for p in m.group(1).split("|")]
        named = {p.split("=", 1)[0].strip(): p.split("=", 1)[1].strip() for p in parts if "=" in p}
        pos = [p for p in parts if "=" not in p]
        name = " ".join(pos[:2]).strip()
        page = pos[2] if len(pos) > 2 and pos[2] else (f"{name} ({named['dab']})" if "dab" in named else name)
        if "nolink" in named:
            page = None
        return name, page
    page = upcoming.link_target(c)
    name = re.sub(r"\s*\((?:c|ic|C|IC)\)", "", upcoming.plain(c)).strip()
    return name, page


def parse_champions(wikitext: str) -> list[dict]:
    """The 'Current champions' table: [{division, name, page}], heaviest first."""
    i = wikitext.find("==Current champions")
    if i < 0:
        return []
    seg = upcoming.strip_refs(wikitext[i:])
    seg = seg[: seg.find("\n|}")]
    out, wc = [], None
    for row in seg.split("\n|-")[1:]:
        gender = None
        for c in (_cell(x) for x in row.split("\n|")[1:]):
            m = re.match(r"\[\[([^\]|]+\(MMA\))", c)
            if m:
                wc = division_name(m.group(1))
                continue
            if c in ("M", "W"):
                gender = c
                continue
            if gender and wc and "[[" in c:
                name, page = parse_name(c)
                out.append({"division": ("Women's " if gender == "W" else "") + wc, "name": name, "page": page})
                break
    return sorted(out, key=lambda r: DIVISIONS.index(r["division"]) if r["division"] in DIVISIONS else 99)


def parse_roster(wikitext: str) -> list[dict]:
    """Every fighter in the 'Debuted fighters' tables: [{division, name, page, nickname}]."""
    i = wikitext.find("==Debuted fighters==")
    if i < 0:
        return []
    body = wikitext[i:]
    end = re.search(r"\n==[^=]", body[5:])
    body = body[: end.start() + 5] if end else body
    out = []
    heads = list(re.finditer(r"^===\s*(.*?)\s*===", body, re.M))
    for k, h in enumerate(heads):
        part = body[h.end(): heads[k + 1].start() if k + 1 < len(heads) else len(body)]
        div = division_name(h.group(1))
        for cells in upcoming._table_rows(part, "{|", 9):
            name, page = parse_name(cells[1])
            if not name:
                continue
            nick = upcoming.plain(_cell(cells[4])).strip("'\" ")
            out.append({"division": div, "name": name, "page": page, "nickname": nick})
    return out


def match_ids(people: list[dict], fights: pd.DataFrame, fighters: pd.DataFrame, today: dt.date) -> None:
    """Add 'fighter_id' to each person. An exact (accent- and case-blind) name that belongs to one
    ufcstats fighter is taken as is; any other name goes through the card's matcher (src/upcoming.py),
    which also separates fighters who share a name by weight class and recent activity."""
    keys: dict[str, set] = {}
    for f in fighters.itertuples():
        for n in (f.name, f.alt_name):
            if isinstance(n, str) and n:
                keys.setdefault(name_key(n), set()).add(f.fighter_id)
    for f in fights.itertuples():
        keys.setdefault(name_key(f.red_name), set()).add(f.red_id)
        keys.setdefault(name_key(f.blue_name), set()).add(f.blue_id)
    rest = []
    for p in people:
        ids = keys.get(name_key(p["name"]), set())
        if len(ids) == 1:
            p["fighter_id"] = next(iter(ids))
        else:
            rest.append(p)
    if rest:
        bouts = [{"red_name": a["name"], "blue_name": b["name"], "weight_class": a["division"]}
                 for a, b in zip(rest[::2], rest[1::2] + [rest[0]] * (len(rest) % 2))]
        upcoming.match_fighters(bouts, today, fights=fights, fighters=fighters)
        for k, p in enumerate(rest):
            p["fighter_id"] = bouts[k // 2]["red_id" if k % 2 == 0 else "blue_id"]


# --------------------------------------------------------------------------
# Wikipedia: photos (free licences only)
# --------------------------------------------------------------------------
def _query(params: dict, refresh: bool) -> dict:
    """One MediaWiki API query, cached. Slow and polite: a pause after each request, and when Wikipedia
    says "too many requests" we wait as long as it asks (or a minute) and try again, up to 4 times."""
    key = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    name = f"wiki_q_{key}.json"
    for attempt in range(5):
        try:
            cached = (upcoming.RAW_UP / name).exists() and upcoming.fetched_at(name) is not None
            txt = upcoming._get(upcoming.WIKI_API, name, refresh,
                                params={"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", **params})
            if not cached:
                time.sleep(2.0)
            return json.loads(txt)
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 429 or attempt == 4:
                raise
            wait = int(e.response.headers.get("Retry-After", "60") or 60)
            print(f"   Wikipedia asked us to slow down; waiting {wait}s")
            time.sleep(min(wait, 300))


def lookup_pages(titles: list[str], refresh: bool = False) -> dict[str, dict]:
    """{asked title: {page, description, thumb, file}} for the titles that exist."""
    out = {}
    for k in range(0, len(titles), BATCH):
        part = titles[k:k + BATCH]
        q = _query({"prop": "pageimages|description", "piprop": "thumbnail|name", "pithumbsize": str(THUMB_PX),
                    "pilicense": "free", "redirects": "1", "titles": "|".join(part)}, refresh).get("query", {})
        alias = {}
        for kind in ("normalized", "redirects"):
            for m in q.get(kind, []):
                alias[m["from"]] = m["to"]
        pages = {p["title"]: p for p in q.get("pages", []) if not p.get("missing") and not p.get("invalid")}
        for t in part:
            final = t
            for _ in range(3):
                final = alias.get(final, final)
            p = pages.get(final)
            if p:
                out[t] = {"page": p["title"], "description": p.get("description", ""),
                          "thumb": (p.get("thumbnail") or {}).get("source"), "file": p.get("pageimage")}
    return out


def credits(files: list[str], refresh: bool = False) -> dict[str, dict]:
    """{file name: {artist, license, license_url}} from the files' Commons metadata."""
    out = {}
    for k in range(0, len(files), BATCH):
        part = files[k:k + BATCH]
        q = _query({"prop": "imageinfo", "iiprop": "extmetadata",
                    "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl",
                    "titles": "|".join("File:" + f for f in part)}, refresh).get("query", {})
        for p in q.get("pages", []):
            meta = ((p.get("imageinfo") or [{}])[0]).get("extmetadata", {})
            val = lambda k: re.sub(r"<[^>]+>", " ", (meta.get(k) or {}).get("value", "")).strip()
            out[p["title"].split(":", 1)[1].replace(" ", "_")] = {
                "artist": clean_artist(val("Artist")), "license": re.sub(r"\s+", " ", val("LicenseShortName")),
                "license_url": val("LicenseUrl")}
    return out


def clean_artist(s: str) -> str:
    """Commons author text, tidied: 'Unknown authorUnknown author' -> 'Unknown author'."""
    s = re.sub(r"\s+", " ", s or "").strip()
    h = len(s) // 2
    if s[:h] and (s[:h] == s[h:] or s[:h] == s[h + 1:]):
        s = s[:h].strip()
    return s[:80]


def is_fighter_page(info: dict) -> bool:
    return "martial art" in (info.get("description") or "").lower()


def photos(wanted: dict[str, list[str]], today: dt.date, refresh: bool = False) -> dict[str, dict | None]:
    """wanted: {fighter_id: article titles to try, in order}. Returns {fighter_id: photo or None},
    using and updating data/photo_cache.json."""
    cache = json.loads(PHOTO_CACHE.read_text(encoding="utf-8")) if PHOTO_CACHE.exists() else {}
    stale = lambda e: (today - dt.date.fromisoformat(e["checked"])).days > PHOTO_RECHECK_DAYS
    todo = {fid: ts for fid, ts in wanted.items()
            if fid not in cache or stale(cache[fid]) or cache[fid].get("tried") != ts}
    if todo:
        print(f"   looking up {len(todo)} fighters' Wikipedia photos")
        found = lookup_pages(sorted({ts[0] for ts in todo.values()}), refresh)       # first choice for everyone,
        second = sorted({ts[1] for ts in todo.values() if len(ts) > 1                # then the next only if needed
                         and not (ts[0] in found and is_fighter_page(found[ts[0]]))})
        found.update(lookup_pages(second, refresh) if second else {})
        files = sorted({i["file"] for i in found.values() if i["thumb"] and i["file"] and is_fighter_page(i)})
        cred = credits(files, refresh) if files else {}
        for fid, ts in todo.items():
            info = next((found[t] for t in ts if t in found and is_fighter_page(found[t])), None)
            ok = bool(info and info["thumb"] and info["file"] in cred and cred[info["file"]]["license"])
            cache[fid] = {"tried": ts, "checked": str(today), "page": info["page"] if info else None,
                          "photo": {"src": info["thumb"], "file": info["file"], **cred[info["file"]]} if ok else None}
        PHOTO_CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return {fid: cache[fid] for fid in wanted}


# --------------------------------------------------------------------------
# Assemble
# --------------------------------------------------------------------------
def _r(v, d=1):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else round(float(v), d)


def career(fights: pd.DataFrame, stats: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    from .export import career_totals, last_standard_division
    T = career_totals(fights, stats, rounds)
    T["division"] = last_standard_division(fights)
    return T


def build(refresh: bool = False, today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    fighters = pd.read_parquet(PROCESSED / "fighters.parquet")
    stats = pd.read_parquet(PROCESSED / "fight_stats.parquet")
    rounds = pd.read_parquet(PROCESSED / "fight_stats_rounds.parquet")
    elo = pd.read_parquet(PROCESSED / "elo_current.parquet").set_index("fighter_id")
    T = career(fights, stats, rounds)

    title, page = upcoming.wiki_page(ROSTER_PAGE, refresh)
    champs, roster = parse_champions(page), parse_roster(page)
    match_ids(champs + roster, fights, fighters, today)
    on_roster = {p["fighter_id"]: p for p in roster}
    champ_of = {c["fighter_id"]: c["division"] for c in champs}

    F = fighters.set_index("fighter_id")
    ids = list(dict.fromkeys(list(T.index) + list(on_roster) + list(champ_of)))
    want = {}
    for fid in ids:
        r = on_roster.get(fid)
        if r and r.get("page"):
            want[fid] = [r["page"]]
        elif fid in T.index and T.loc[fid, "fights"] >= PAST_MIN_FIGHTS and fid in F.index:
            n = F.loc[fid, "name"]
            want[fid] = [n, f"{n} (fighter)"]
    pics = photos(want, today, refresh)

    rows = []
    for fid in ids:
        f = F.loc[fid] if fid in F.index else None
        t = T.loc[fid] if fid in T.index else None
        r = on_roster.get(fid, {})
        name = (f["name"] if f is not None else None) or r.get("name")
        if not name:
            continue
        dob = f["dob"] if f is not None else None
        age = None if dob is None or pd.isna(dob) else int((pd.Timestamp(today) - dob).days // 365.25)
        mins = t["minutes"] if t is not None else 0
        div = champ_of.get(fid) or r.get("division") or (t["division"] if t is not None and isinstance(t["division"], str) else None)
        pic = (pics.get(fid) or {}).get("photo")
        e = elo.loc[fid] if fid in elo.index else None
        nick = (f["nickname"] if f is not None and isinstance(f["nickname"], str) else "") or r.get("nickname", "")
        rows.append({
            "id": fid, "name": name, "nickname": nick,
            "division": div, "active": fid in on_roster or fid in champ_of, "champion": champ_of.get(fid),
            "record": None if t is None else f"{int(t['win'])}-{int(t['loss'])}-{int(t['draw'])}",
            "ufc_fights": 0 if t is None else int(t["fights"]),
            "last_fight": None if t is None or pd.isna(t["last_fight"]) else str(t["last_fight"].date()),
            "stance": f["stance"] if f is not None and isinstance(f["stance"], str) else None,
            "height_in": None if f is None else _r(f["height_in"], 0),
            "reach_in": None if f is None else _r(f["reach_in"], 0), "age": age,
            "elo": None if e is None else round(float(e["elo"])),
            "elo_peak": None if e is None else round(float(e["elo_peak"])),
            "sig_per_min": _r(t["sig_landed"] / mins, 2) if mins else None,
            "sig_acc_pct": _r(100 * t["sig_landed"] / t["sig_att"], 0) if t is not None and t["sig_att"] else None,
            "absorbed_per_min": _r(t["opp_sig_landed"] / mins, 2) if mins else None,
            "td_per_15": _r(15 * t["td_landed"] / mins, 2) if mins else None,
            "td_def_pct": _r(100 * (1 - t["opp_td_landed"] / t["opp_td_att"]), 0) if t is not None and t["opp_td_att"] else None,
            "sub_per_15": _r(15 * t["sub_att"] / mins, 2) if mins else None,
            "ko_wins": None if t is None else int(t["ko_win"]),
            "dec_wins": None if t is None else int(t["dec_win"]),
            "wiki": (pics.get(fid) or {}).get("page"),
            "photo": None if not pic else {"src": pic["src"].split("?")[0], "credit": clean_artist(pic["artist"]) or "unknown author",
                                           "license": pic["license"], "license_url": pic["license_url"],
                                           "file_page": f"https://commons.wikimedia.org/wiki/File:{pic['file']}"},
            "ufcstats_url": f["fighter_url"] if f is not None and isinstance(f["fighter_url"], str) else None,
        })
    rows.sort(key=lambda x: name_key(x["name"]))
    unmatched = [p["name"] for p in champs + roster if p["fighter_id"] not in F.index and p["fighter_id"] not in T.index]
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roster_source": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')} (Wikipedia, CC BY-SA 4.0)",
        "stats_source": "ufcstats.com fight data (UFC bouts only), computed in src/roster.py",
        "photo_rule": "Lead image of the fighter's Wikipedia article, only if freely licensed; shown colour-filtered. "
                      "Credit and licence on each fighter.",
        "champions": [{"division": c["division"], "id": c["fighter_id"]} for c in champs],
        "counts": {"fighters": len(rows), "active": sum(r["active"] for r in rows),
                   "photos": sum(r["photo"] is not None for r in rows), "roster_not_in_ufcstats": len(unmatched)},
        "fighters": rows,
    }


def write_report(d: dict) -> None:
    c = d["counts"]
    lines = ["# Fighters page data", "", f"Built {d['generated_at']}.", "",
             f"- Fighters: {c['fighters']} (on the current roster: {c['active']})",
             f"- With a free-licensed photo: {c['photos']}",
             f"- Roster names with no ufcstats profile yet (shown without stats): {c['roster_not_in_ufcstats']}", "",
             "## Champions", ""]
    by = {f["id"]: f for f in d["fighters"]}
    lines += [f"- {ch['division']}: {by[ch['id']]['name'] if ch['id'] in by else ch['id']}" for ch in d["champions"]]
    (REPORTS / "fighters.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    d = build(refresh="--refresh" in argv)
    OUT.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    write_report(d)
    c = d["counts"]
    print(f"Wrote {OUT.relative_to(WEB.parent)}: {c['fighters']} fighters, {c['active']} on the roster, "
          f"{len(d['champions'])} champions, {c['photos']} photos ({OUT.stat().st_size // 1024} KB).")


if __name__ == "__main__":
    main()
