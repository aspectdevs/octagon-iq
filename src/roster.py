"""Every UFC fighter, past and present, for the dashboard's Fighters page -> web/data/fighters.json.

Usage:  python -m src.roster [--refresh]      (--refresh ignores the 6-hour page cache)

Where each part comes from:
- Fighters, records and career numbers: every fighter with a UFC bout in the fight table (ufcstats.com,
  plus the Wikipedia backup results, see src/backfill.py), computed here from the same tables as the
  model. Ratings: the Elo replay (src/elo.py).
- Who is on the roster now, and the champions: Wikipedia's "List of current UFC fighters", read through
  the MediaWiki API. Names are matched to ufcstats IDs like the card's (src/upcoming.py).
- Photos: freely licensed images on Wikimedia Commons only, with author and licence: the lead image of
  the fighter's Wikipedia article (an article counts only if its short description says "martial
  artist"), else their Wikidata photo, else a file in their Commons category that names them. Each must
  be at least MIN_SIDE px on its short side and sharp; a small copy is checked once for sharpness and
  for where the person is, so the page can crop around them. Everything is kept in
  data/photo_cache.json and re-checked after PHOTO_RECHECK_DAYS, so a weekly run only asks about new
  names and new photos. A fighter with no free photo gets their ESPN headshot if Wikidata lists their
  ESPN fighter ID: the page loads it from ESPN (nothing is copied here), credited to ESPN. Those photos
  are ESPN's, not free; the project owner chose to show them.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from urllib.parse import quote, unquote

import requests

import numpy as np
import pandas as pd

from . import upcoming
from .config import DATA, PROCESSED, REFERENCE, REPORTS, USER_AGENT, WEB
from .odds import name_key

ROSTER_PAGE = "List of current UFC fighters"
PHOTO_CACHE = DATA / "photo_cache.json"
PHOTO_OVERRIDES = REFERENCE / "photo_overrides.csv"   # fighter,commons_file,fx,fy,note: a chosen photo or face position
OUT = WEB / "data" / "fighters.json"
PHOTO_RECHECK_DAYS = 90
MIN_SIDE = 360                # pixels on the photo's short side; smaller originals look blurry on the page
MIN_SHARP = 40                # variance of the Laplacian on a 330 px copy; below this a photo is too soft
ANALYSE_PX = 330              # photos are checked on a copy this size
DOWNLOAD_PX = 500             # ...made from Wikimedia's 500 px thumbnail (other sizes are rate-limited for scripts)
ANALYSIS_V = 2                # bump when analyse() changes: photos checked by an older version are checked again
PROVISIONAL_SIDE = 500        # a photo not checked yet (Wikimedia refused) is shown only if at least this big
MAX_REFUSED = 10            # after this many "too many requests" answers, stop downloading until the next run
SMALL_SIDE = 180              # a fighter with no photo that passes the rules above gets their biggest free photo of at
SMALL_SHARP = 20              # least this size and sharpness instead (marked "small"): a soft photo beats no photo
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
BATCH = 50                    # titles per MediaWiki API request (its limit)
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
WDQS = "https://query.wikidata.org/sparql"
WD_QUERY = """SELECT ?p ?label ?img ?cat ?espn ?ufc ?article WHERE {
  { ?p wdt:P9722 [] } UNION { ?p wdt:P2818 [] } UNION { ?p wdt:P106 wd:Q11607585 }
  { ?p wdt:P18 ?img } UNION { ?p wdt:P373 ?cat } UNION { ?p wdt:P10073 ?espn }
  OPTIONAL { ?p wdt:P9722 ?ufc }
  OPTIONAL { ?article schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> }
  OPTIONAL { ?p rdfs:label ?label . FILTER(LANG(?label) = "en") }
}"""                            # MMA fighters (occupation, Sherdog ID or UFC athlete ID) with a photo, category or ESPN ID
ESPN_HEADSHOT = "https://a.espncdn.com/i/headshots/mma/players/full/{}.png"   # ESPN's own headshot for an ESPN fighter ID
ESPN_PAGE = "https://www.espn.com/mma/fighter/_/id/{}"
MEN = ["Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight", "Lightweight", "Featherweight",
       "Bantamweight", "Flyweight"]
DIVISIONS = MEN + ["Women's Bantamweight", "Women's Flyweight", "Women's Strawweight", "Women's Featherweight"]


# --------------------------------------------------------------------------
# Wikipedia: roster and champions
# --------------------------------------------------------------------------
def fold(s: str) -> str:
    """Lower case without accents."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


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
# Photos (free licences only): Wikipedia lead images, Wikidata, Wikimedia Commons
# --------------------------------------------------------------------------
def _query(params: dict, refresh: bool, api: str = upcoming.WIKI_API) -> dict:
    """One MediaWiki API query (Wikipedia or Commons), cached. Slow and polite: a pause after each
    request, and when the server says "too many requests" we wait as long as it asks and try again."""
    key = hashlib.md5(json.dumps([api, params], sort_keys=True).encode()).hexdigest()[:16]
    name = f"wiki_q_{key}.json"
    for attempt in range(5):
        try:
            cached = (upcoming.RAW_UP / name).exists() and upcoming.fetched_at(name) is not None
            txt = upcoming._get(api, name, refresh,
                                params={"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", **params})
            if not cached:
                time.sleep(2.0)
            return json.loads(txt)
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 429 or attempt == 4:
                raise
            wait = int(e.response.headers.get("Retry-After", "60") or 60)
            print(f"   Wikimedia asked us to slow down; waiting {wait}s")
            time.sleep(min(wait, 300))


def lookup_pages(titles: list[str], refresh: bool = False) -> dict[str, dict]:
    """{asked title: {page, description, file, qid}} for the Wikipedia titles that exist. 'file' is the
    article's lead image if it is freely licensed; 'qid' is the article's Wikidata item."""
    out = {}
    for k in range(0, len(titles), BATCH):
        part = titles[k:k + BATCH]
        q = _query({"prop": "pageimages|description|pageprops", "piprop": "name", "pilicense": "free",
                    "ppprop": "wikibase_item", "redirects": "1", "titles": "|".join(part)}, refresh).get("query", {})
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
                out[t] = {"page": p["title"], "description": p.get("description", ""), "file": p.get("pageimage"),
                          "qid": (p.get("pageprops") or {}).get("wikibase_item")}
    return out


def is_fighter_page(info: dict) -> bool:
    return "martial art" in (info.get("description") or "").lower()


def wikidata_people(refresh: bool = False) -> list[dict]:
    """Every mixed martial artist on Wikidata that has a photo, a Commons category or an ESPN fighter ID
    (one query): [{qid, label, images, category, espn, ufc, article}]."""
    txt = upcoming._get(WDQS, "wikidata_mma_people.json", refresh,
                        params={"query": WD_QUERY, "format": "json"})
    items: dict[str, dict] = {}
    for b in json.loads(txt)["results"]["bindings"]:
        v = lambda k: (b.get(k) or {}).get("value")
        it = items.setdefault(v("p").rsplit("/", 1)[1], {"label": None, "images": [], "category": None,
                                                         "espn": None, "ufc": None, "article": None})
        it["qid"] = v("p").rsplit("/", 1)[1]
        if v("label"):
            it["label"] = v("label")
        if v("img"):
            f = unquote(v("img").rsplit("/", 1)[1]).replace(" ", "_")
            if f not in it["images"]:
                it["images"].append(f)
        if v("cat"):
            it["category"] = v("cat")
        if v("espn") and re.fullmatch(r"\d+", v("espn")):
            it["espn"] = v("espn")
        if v("ufc"):
            it["ufc"] = v("ufc")
        if v("article"):
            it["article"] = unquote(v("article").rsplit("/wiki/", 1)[1]).replace("_", " ")
    for it in items.values():
        it["images"].sort()
    return list(items.values())


def wikidata_match(people: list[dict], who: dict[str, dict]) -> dict[str, dict]:
    """who: {fighter_id: {name, qid, page}}. Returns {fighter_id: Wikidata item}. Matched by the
    Wikidata item of the fighter's Wikipedia article; failing that by UFC athlete ID (the ufc.com
    address is the name, e.g. 'jon-jones'); failing that by a name that only one fighter here and
    only one Wikidata person (one with a UFC athlete ID) have."""
    by_qid = {p["qid"]: p for p in people}
    by_article = {p["article"]: p for p in people if p["article"]}
    by_ufc, by_name = {}, {}
    for p in people:
        if p["ufc"]:
            by_ufc.setdefault(re.sub(r"-\d+$", "", p["ufc"].lower()), []).append(p)
        if p["label"]:
            by_name.setdefault(name_key(p["label"]), []).append(p)
    counts = Counter(name_key(w["name"]) for w in who.values())
    out = {}
    for fid, w in who.items():
        p = by_qid.get(w.get("qid")) or (by_article.get(w["page"]) if w.get("page") else None)
        k = name_key(w["name"])
        if not p and not w.get("qid") and counts[k] == 1:
            c = by_ufc.get(k.replace(" ", "-"), [])
            c = c or [x for x in by_name.get(k, []) if x["ufc"]]
            p = c[0] if len(c) == 1 else None
        if p:
            out[fid] = p
    return out


def category_files(category: str, refresh: bool = False) -> list[str]:
    """Files in a fighter's Commons category whose name mentions them and no one else ('X vs Y' and
    group shots are left out)."""
    q = _query({"list": "categorymembers", "cmtitle": "Category:" + category, "cmtype": "file",
                "cmlimit": "100"}, refresh, api=COMMONS_API).get("query", {})
    sur = fold(category.split("(")[0]).split()[-1:] or [""]
    out = []
    for m in q.get("categorymembers", []):
        t = m["title"].split(":", 1)[1]
        low = fold(t)
        if sur[0] in low and not re.search(r"\bvs\b|\bversus\b| and | & |team|group|poster|card", low) \
                and t.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            out.append(t.replace(" ", "_"))
    return out


def file_info(files: list[str], refresh: bool = False) -> dict[str, dict]:
    """{file: {w, h, mime, artist, license, license_url}} from Wikimedia Commons."""
    out = {}
    for k in range(0, len(files), BATCH):
        part = files[k:k + BATCH]
        q = _query({"prop": "imageinfo", "iiprop": "size|mime|extmetadata",
                    "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl",
                    "titles": "|".join("File:" + f for f in part)}, refresh, api=COMMONS_API).get("query", {})
        alias = {m["to"]: m["from"] for m in q.get("normalized", [])}
        for p in q.get("pages", []):
            ii = (p.get("imageinfo") or [None])[0]
            if not ii:
                continue
            meta = ii.get("extmetadata", {})
            val = lambda k: re.sub(r"<[^>]+>", " ", (meta.get(k) or {}).get("value", "")).strip()
            f = alias.get(p["title"], p["title"]).split(":", 1)[1].replace(" ", "_")
            out[f] = {"w": ii.get("width"), "h": ii.get("height"), "mime": ii.get("mime"),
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


def file_urls(f: str) -> tuple[str, str]:
    """(original URL, thumbnail URL prefix) of a Commons file; a thumbnail is prefix + '330px-' + name."""
    h = hashlib.md5(f.encode("utf-8")).hexdigest()
    enc = quote(f, safe="()!,'*-_.~")
    base = "https://upload.wikimedia.org/wikipedia/commons"
    return f"{base}/{h[0]}/{h[:2]}/{enc}", f"{base}/thumb/{h[0]}/{h[:2]}/{enc}/"


def analyse(img) -> dict:
    """Sharpness and where the face is, from a small copy of the photo (a PIL image).
    sharp: variance of the Laplacian (low = soft or blurry). fx, fy: percent across and down the photo
    of the face's centre. The person is the largest skin-coloured area high in the frame (standard
    YCbCr skin bounds, wide enough for dark skin under coloured arena light); the face is the top of
    that area on its centre line (so raised arms don't count), and its centre sits about half a
    face-width below its top. The page puts that point a third of the way down the crop. A large
    skin-toned background (gold curtains, wood) can fool it: photo_overrides.csv can set the face
    position by hand. No skin found -> (50, 25). v: version of this method."""
    from PIL import Image
    from scipy import ndimage
    im = img.convert("RGB")
    im.thumbnail((ANALYSE_PX, ANALYSE_PX * 3), Image.LANCZOS)
    a = np.asarray(im, dtype=float)
    gray = a @ np.array([0.299, 0.587, 0.114])
    sharp = float(ndimage.laplace(gray).var())
    ycc = np.asarray(im.convert("YCbCr"), dtype=int)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    skin = ndimage.binary_opening((cr >= 135) & (cr <= 180) & (cb >= 85) & (cb <= 135) & (y >= 45), iterations=2)
    lab, n = ndimage.label(skin)
    h, w = skin.shape
    best, best_score = None, 0.0
    for i, (sl, s) in enumerate(zip(ndimage.find_objects(lab), ndimage.sum(skin, lab, range(1, n + 1))), 1):
        if s < 0.003 * h * w:
            continue
        score = s * (1.5 - sl[0].start / h)            # faces are high in the frame
        if score > best_score:
            best, best_score = (i, sl), score
    if best is None:
        return {"sharp": round(sharp, 1), "fx": 50, "fy": 25, "v": ANALYSIS_V}
    i, sl = best
    body = lab == i
    cx = int(np.median(np.nonzero(body)[1]))           # the body's centre line
    lo, hi = max(0, cx - int(0.06 * w)), cx + int(0.06 * w) + 1
    band = body[:, lo:hi]
    rows = np.nonzero(band.sum(1) >= max(2, band.shape[1] // 4))[0]
    top = int(rows[0]) if len(rows) else sl[0].start
    lo, hi = max(0, cx - int(0.15 * w)), cx + int(0.15 * w) + 1
    cols = np.nonzero(body[top: top + max(3, int(0.05 * h)), lo:hi].any(0))[0]
    left, right = (lo + cols.min(), lo + cols.max()) if len(cols) else (cx, cx + int(0.1 * w))
    fy = min(h - 1, top + 0.55 * (right - left + 1))
    return {"sharp": round(sharp, 1), "fx": int(round(100 * (left + right) / 2 / w)), "fy": int(round(100 * fy / h)),
            "v": ANALYSIS_V}


def _download(url: str):
    from PIL import Image
    for attempt in range(3):
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
        if r.status_code in (429, 503) and attempt < 2:
            time.sleep(max(min(int(r.headers.get("Retry-After", "30") or 30), 120), 30))
            continue
        r.raise_for_status()
        time.sleep(3)
        return Image.open(io.BytesIO(r.content))


def good_enough(info: dict | None) -> bool:
    return bool(info and info.get("license") and info.get("mime") in IMAGE_TYPES
                and min(info.get("w") or 0, info.get("h") or 0) >= MIN_SIDE)


def small_ok(info: dict | None) -> bool:
    return bool(info and info.get("license") and info.get("mime") in IMAGE_TYPES
                and min(info.get("w") or 0, info.get("h") or 0) >= SMALL_SIDE)


def needs_check(info: dict) -> bool:
    """Only wide photos (the person may be off centre) and smaller ones (may be soft) are downloaded
    and checked; a large upright photo is taken as sharp and framed from the top centre."""
    return info["w"] / info["h"] > 0.85 or min(info["w"], info["h"]) < 700


def can_wait(info: dict) -> bool:
    """A photo big enough to look sharp without the check (at least PROVISIONAL_SIDE on the short side)
    and not wide (so the person is almost surely in the middle): shown before it has been checked."""
    return min(info["w"], info["h"]) >= PROVISIONAL_SIDE and info["w"] / info["h"] <= 1.2


def read_overrides(wanted: dict[str, dict], path=None) -> dict[str, dict]:
    """{fighter_id: {file, fx, fy}} from data/reference/photo_overrides.csv. 'fighter' is the name as the
    site shows it (accents and case don't matter) or a ufcstats fighter ID. 'commons_file' (optional) is
    a file on Wikimedia Commons, with or without 'File:', tried before the others; it must still pass the
    size and licence rules. 'fx', 'fy' (optional) are where the face is, percent across and down the
    fighter's photo, for the rare photo the automatic check gets wrong."""
    path = path or PHOTO_OVERRIDES
    if not path.exists():
        return {}
    by_name: dict[str, list] = {}
    for fid, w in wanted.items():
        by_name.setdefault(name_key(w["name"]), []).append(fid)
    num = lambda v: int(float(v)) if str(v).strip() else None
    out = {}
    for r in pd.read_csv(path, dtype=str).fillna("").to_dict("records"):
        f = re.sub(r"^(?:File|Image):", "", r.get("commons_file", "").strip(), flags=re.I).replace(" ", "_") or None
        fx, fy = num(r.get("fx", "")), num(r.get("fy", ""))
        who = r.get("fighter", "").strip()
        ids = [who] if who in wanted else by_name.get(name_key(who), [])
        if len(ids) == 1 and (f or fx is not None or fy is not None):
            out[ids[0]] = {"file": f, "fx": fx, "fy": fy}
        elif who:
            print(f"   photo_overrides.csv: '{who}' is {'not a fighter here' if not ids else 'more than one fighter; use the ID'}")
    return out


def photos(wanted: dict[str, dict], today: dt.date, refresh: bool = False) -> dict[str, dict]:
    """wanted: {fighter_id: {name, titles}} (Wikipedia titles to try, in order). Returns
    {fighter_id: {page, photo}}: the fighter's Wikipedia article (or None) and the best free photo
    (or None). Candidates, most trusted first: a row in PHOTO_OVERRIDES, the article's lead image, the Wikidata photo, then
    files in the fighter's Commons category. A photo must be at least MIN_SIDE pixels on its short
    side and sharp (MIN_SHARP); data/photo_cache.json keeps every lookup and check."""
    cache = json.loads(PHOTO_CACHE.read_text(encoding="utf-8")) if PHOTO_CACHE.exists() else {}
    if cache.get("version") != 2:
        cache = {"version": 2, "fighters": {}, "files": {}}
    F, Fi = cache["fighters"], cache["files"]
    stale = lambda e: (today - dt.date.fromisoformat(e["checked"])).days > PHOTO_RECHECK_DAYS

    todo = {fid: w["titles"] for fid, w in wanted.items()
            if fid not in F or stale(F[fid]) or F[fid].get("tried") != w["titles"]}
    if todo:
        print(f"   looking up {len(todo)} fighters on Wikipedia")
        found = lookup_pages(sorted({ts[0] for ts in todo.values()}), refresh)
        second = sorted({t for ts in todo.values() if not (ts[0] in found and is_fighter_page(found[ts[0]]))
                         for t in ts[1:]})
        found.update(lookup_pages(second, refresh) if second else {})
        for fid, ts in todo.items():
            info = next((found[t] for t in ts if t in found and is_fighter_page(found[t])), None)
            F[fid] = {"tried": ts, "checked": str(today), "page": info and info["page"],
                      "lead": info and info["file"], "qid": info and info["qid"]}

    wd = wikidata_match(wikidata_people(refresh), {fid: {"name": w["name"], "qid": F[fid]["qid"], "page": F[fid]["page"]}
                                                   for fid, w in wanted.items()})
    chosen = read_overrides(wanted)
    cands = {fid: list(dict.fromkeys([f for f in [chosen.get(fid, {}).get("file"), F[fid]["lead"]] + (wd[fid]["images"] if fid in wd else []) if f]))
             for fid in wanted}

    def details(files: list[str]) -> None:
        new = [f for f in dict.fromkeys(files) if f not in Fi or stale(Fi[f])]
        if new:
            print(f"   reading details of {len(new)} photos on Wikimedia Commons")
            got = file_info(new, refresh)
            for f in new:
                Fi[f] = {**Fi.get(f, {}), **got.get(f, {"license": ""}), "checked": str(today)}

    save = lambda: PHOTO_CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    ok = lambda f: (good_enough(Fi.get(f)) and "fx" in Fi[f] and (Fi[f]["sharp"] is None or Fi[f]["sharp"] >= MIN_SHARP)
                    and not (Fi[f].get("pending") and not can_wait(Fi[f])))
    n = {"read": 0, "refused": 0}

    def check(f: str) -> None:
        """Downloads the photo once (a 500 px copy) to find the face and measure sharpness, unless
        Wikimedia has already refused MAX_REFUSED times this run."""
        if n["refused"] >= MAX_REFUSED:
            return
        i = Fi[f]
        orig, thumb = file_urls(f)
        try:
            i.update(analyse(_download(thumb + f"{DOWNLOAD_PX}px-" + quote(f, safe="()!,'*-_.~")
                                       if i["w"] > DOWNLOAD_PX else orig)))
            i.pop("pending", None)
            n["read"] += 1
            if n["read"] % 50 == 0:
                print(f"     checked {n['read']} photos")
                save()
        except (requests.RequestException, OSError) as e:
            n["refused"] += isinstance(e, requests.HTTPError) and e.response is not None \
                and e.response.status_code in (429, 503)
            print(f"   could not read {f}: {str(e)[:60]}")
            if n["refused"] == MAX_REFUSED:
                print("   Wikimedia asked us to slow down: the photos left wait for the next run")

    def usable(f: str, frame: bool = False) -> bool:
        """Checks a photo the first time it is needed. A fighter's photos are tried in order and the
        first good one wins, so most fighters need no download at all. frame=True (the champions'
        narrow panels) checks every photo; a photo checked by an older analyse() is checked again,
        keeping the old result if Wikimedia refuses. A photo that can't be checked this run is used
        for now, framed from the top centre, only if it is large and not wide (can_wait); it is
        marked pending and checked on a later run."""
        i = Fi.get(f)
        if not good_enough(i):
            return False
        old = i.get("v", 1) < ANALYSIS_V and (i.get("sharp") is not None or frame)
        if "fx" not in i or old or i.get("pending"):
            if not needs_check(i) and not frame:
                i.update({"sharp": None, "fx": 50, "fy": 25, "v": ANALYSIS_V})
                i.pop("pending", None)
                return ok(f)
            check(f)
            if "fx" not in i and can_wait(i):
                i.update({"sharp": None, "fx": 50, "fy": 25, "pending": True})
        return ok(f)

    details([f for c in cands.values() for f in c])
    # champions first, then the current roster, so a limited run spends its downloads where they show most
    order = sorted(cands, key=lambda fid: wanted[fid].get("prio", 2))
    pick = {fid: next((f for f in cands[fid] if usable(f, wanted[fid].get("frame", False))), None) for fid in order}
    # Commons category only for fighters with nothing usable yet
    more = {fid: wd[fid]["category"] for fid in wanted if fid in wd and wd[fid]["category"] and not pick[fid]}
    extra: dict[str, list[str]] = {}
    if more:
        extra = {fid: category_files(cat, refresh) for fid, cat in sorted(more.items(), key=lambda kv: wanted[kv[0]].get("prio", 2))}
        details([f for c in extra.values() for f in c])
        for fid, c in extra.items():
            c = sorted(c, key=lambda f: -min(Fi[f].get("w") or 0, Fi[f].get("h") or 0))
            pick[fid] = next((f for f in c if usable(f, wanted[fid].get("frame", False))), None)
    # Still nothing: the biggest free photo that is smaller or softer than the rules above, if it is at
    # least SMALL_SIDE px and SMALL_SHARP sharp. The cards are small, so it still looks fine there.
    small = set()
    for fid in order:
        if pick[fid]:
            continue
        for f in sorted((f for f in dict.fromkeys(cands[fid] + extra.get(fid, [])) if small_ok(Fi.get(f))),
                        key=lambda f: -min(Fi[f]["w"], Fi[f]["h"])):
            i = Fi[f]
            if "fx" not in i or i.get("pending") or i.get("v", 1) < ANALYSIS_V:
                check(f)
            if "fx" not in i or i.get("pending"):
                if i["w"] / i["h"] > 1.2:
                    continue          # wide: the person may be off centre, so it waits until it can be checked
                # not checked yet: framed from the top centre for now and checked on a later run
                i.update({"sharp": i.get("sharp"), "fx": i.get("fx", 50), "fy": i.get("fy", 25), "pending": True})
            if i.get("sharp") is None or i["sharp"] >= SMALL_SHARP:
                pick[fid] = f
                small.add(fid)
                break
    save()
    print(f"   photos checked this run: {n['read']}, refused by Wikimedia: {n['refused']}")

    out = {}
    for fid in wanted:
        f = pick[fid]
        photo = None
        if f:
            i, fix = Fi[f], chosen.get(fid, {})
            # a face position set by hand applies to the photo it was set for (or to any, if no file named)
            hand = {k: fix[k] for k in ("fx", "fy") if fix.get(k) is not None} if fix.get("file") in (None, f) else {}
            orig, thumb = file_urls(f)
            photo = {"orig": orig, "thumb": thumb, "name": quote(f, safe="()!,'*-_.~"), "w": i["w"], "h": i["h"],
                     "fx": i["fx"], "fy": i["fy"], "credit": i["artist"] or "unknown author",
                     **({"small": True} if fid in small else {}),
                     **hand,
                     "license": i["license"], "license_url": i["license_url"],
                     "file_page": f"https://commons.wikimedia.org/wiki/File:{quote(f, safe='()!,*-_.~')}"}
        elif fid in wd and wd[fid].get("espn"):
            # no free photo: ESPN's headshot, loaded by the page from ESPN (not free; credited to ESPN)
            e = wd[fid]["espn"]
            photo = {"espn": ESPN_HEADSHOT.format(e), "fx": 50, "fy": 30, "credit": "ESPN",
                     "license": "© ESPN, not a free licence", "license_url": None, "file_page": ESPN_PAGE.format(e)}
        out[fid] = {"page": F[fid]["page"], "photo": photo}
    return out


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
        r = on_roster.get(fid, {})
        n = (F.loc[fid, "name"] if fid in F.index else None) or r.get("name")
        if n:
            want[fid] = {"name": n, "titles": [r["page"]] if r.get("page") else [n, f"{n} (fighter)"],
                         "frame": fid in champ_of, "prio": 0 if fid in champ_of else 1 if fid in on_roster else 2}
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
            "photo": pic,
            "ufcstats_url": f["fighter_url"] if f is not None and isinstance(f["fighter_url"], str) else None,
        })
    rows.sort(key=lambda x: name_key(x["name"]))
    unmatched = [p["name"] for p in champs + roster if p["fighter_id"] not in F.index and p["fighter_id"] not in T.index]
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roster_source": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')} (Wikipedia, CC BY-SA 4.0)",
        "stats_source": "ufcstats.com fight data (UFC bouts only), computed in src/roster.py",
        "photo_rule": "Freely licensed photos from Wikimedia Commons (the fighter's Wikipedia lead image, their Wikidata "
                      f"photo, or their Commons category), at least {MIN_SIDE} px on the short side and checked for sharpness; "
                      f"one not checked yet is shown only if at least {PROVISIONAL_SIDE} px and not wide. A fighter with "
                      f"nothing that good gets their biggest free photo of at least {SMALL_SIDE} px instead, and a "
                      "fighter with no free photo at all gets their ESPN headshot (ESPN's, not free) if Wikidata "
                      "lists their ESPN fighter ID. Credit and licence on each fighter.",
        "champions": [{"division": c["division"], "id": c["fighter_id"]} for c in champs],
        "counts": {"fighters": len(rows), "active": sum(r["active"] for r in rows),
                   "photos": sum(r["photo"] is not None for r in rows),
                   "espn_photos": sum(bool(r["photo"] and r["photo"].get("espn")) for r in rows),
                   "roster_not_in_ufcstats": len(unmatched)},
        "fighters": rows,
    }


def write_report(d: dict) -> None:
    c = d["counts"]
    lines = ["# Fighters page data", "", f"Built {d['generated_at']}.", "",
             f"- Fighters: {c['fighters']} (on the current roster: {c['active']})",
             f"- With a free-licensed photo: {c['photos'] - c['espn_photos']}",
             f"- With ESPN's headshot instead (not free; loaded from ESPN): {c['espn_photos']}",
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
