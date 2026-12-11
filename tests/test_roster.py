"""src/roster.py: every UFC fighter for the Fighters page (roster, champions, photos, career numbers)."""
import datetime as dt
import json

import pandas as pd
import pytest
import requests

from src import roster as R

PAGE = """Intro.<ref>{{Cite web|url=https://example.org|title=x}}</ref>
==Current champions, weight classes and status==
{| class="wikitable"
!WC !! G !! Champion
|- style="text-align:center;"
|[[Strawweight (MMA)|SW]]
|SW
|115 lb
| style="background:#F19CBB" |W
| style="background:#F19CBB"| [[Mackenzie Dern]]
|{{#invoke:flag|icon|BRA}}
|-style="text-align:center;"
|rowspan=2|[[Flyweight (MMA)|FLW]]
|rowspan=2|125 lb
|style="background:#BBF; "|M
| style="background:#BBF;|[[Joshua Van]]<ref>{{Cite web|url=https://example.org/v|title=v}}</ref>
|-
|style="background:#F19CBB;|W
|style="background:#F19CBB;|[[Natália Silva (fighter)|Natália Silva]]
|-
|style="textalign:left"|[[Light heavyweight (MMA)|LHW]]
|205 lb
|style="background:#BBF;"|M
|style="background:#BBF;"| [[Carlos Ulberg]]
|}

==Debuted fighters==

===Heavyweights (265lb, 120 kg)===
<!--note-->
{| class="wikitable sortable"
!ISO !! Name !! Age !! Ht. !! Nickname !! Result !! Ref !! Endeavor !! MMA
|-
|{{#invoke:flag|icon|USA}}
|{{sortname|Derrick|Lewis}}
|{{age nts|1985|2|7}}
|{{height|ft=6|in=3}}
|''The Black Beast''
|Loss
|<ref>x</ref>
|20–12
|28–14
|-
|{{#invoke:flag|icon|USA}}
|{{sortname|Stephen|Thompson|Stephen Thompson (fighter)}}
|
|
|''Wonderboy''
|
|
|
|
|}
===Women's strawweights (115 lb, 52 kg)===
{| class="wikitable sortable"
!ISO !! Name !! Age !! Ht. !! Nickname !! Result !! Ref !! Endeavor !! MMA
|-
|{{#invoke:flag|icon|BRA}}
|[[Amanda Lemos (fighter)|Amanda Lemos]]
|
|
|''Amandinha''
|
|
|
|
|-
|{{#invoke:flag|icon|USA}}
|Zzyzx Newfighter
|
|
|
|
|
|
|
|-
|{{#invoke:flag|icon|USA}}
|{{sortname|Ana|Example|dab=fighter}}
|
|
|
|
|
|
|
|}

==See also==
"""


def test_division_name():
    assert R.division_name("Light heavyweights (205 lb, 93 kg)") == "Light Heavyweight"
    assert R.division_name("Women's strawweights (115 lb, 52 kg)<!--x-->") == "Women's Strawweight"
    assert R.division_name("Flyweight (MMA)") == "Flyweight"


def test_parse_champions():
    assert R.parse_champions(PAGE) == [   # heaviest first, women after men
        {"division": "Light Heavyweight", "name": "Carlos Ulberg", "page": "Carlos Ulberg"},
        {"division": "Flyweight", "name": "Joshua Van", "page": "Joshua Van"},
        {"division": "Women's Flyweight", "name": "Natália Silva", "page": "Natália Silva (fighter)"},
        {"division": "Women's Strawweight", "name": "Mackenzie Dern", "page": "Mackenzie Dern"}]


def test_parse_roster():
    rows = R.parse_roster(PAGE)
    assert [(r["division"], r["name"], r["page"], r["nickname"]) for r in rows] == [
        ("Heavyweight", "Derrick Lewis", "Derrick Lewis", "The Black Beast"),
        ("Heavyweight", "Stephen Thompson", "Stephen Thompson (fighter)", "Wonderboy"),
        ("Women's Strawweight", "Amanda Lemos", "Amanda Lemos (fighter)", "Amandinha"),
        ("Women's Strawweight", "Zzyzx Newfighter", None, ""),
        ("Women's Strawweight", "Ana Example", "Ana Example (fighter)", "")]


def test_clean_artist():
    assert R.clean_artist("Unknown authorUnknown author") == "Unknown author"
    assert R.clean_artist("Unknown author Unknown author") == "Unknown author"
    assert R.clean_artist("  MMAnytt \n") == "MMAnytt"
    assert R.clean_artist("Bob Bob Smith") == "Bob Bob Smith"


def test_file_urls():
    orig, thumb = R.file_urls("JiriProchazka2022.png")
    assert orig == "https://upload.wikimedia.org/wikipedia/commons/7/74/JiriProchazka2022.png"
    assert thumb == "https://upload.wikimedia.org/wikipedia/commons/thumb/7/74/JiriProchazka2022.png/"
    assert R.file_urls("Luke_Rockhold_2025.jpg")[0].endswith("/3/3c/Luke_Rockhold_2025.jpg")


def test_wikidata_match():
    people = [
        {"qid": "Q1", "label": "Jon Jones", "images": ["JJ.jpg"], "category": None, "ufc": "jon-jones", "article": "Jon Jones"},
        {"qid": "Q2", "label": "Ana Example", "images": ["AE.jpg"], "category": None, "ufc": "ana-example", "article": None},
        {"qid": "Q3", "label": "Bruno Silva", "images": ["B1.jpg"], "category": None, "ufc": None, "article": None},
        {"qid": "Q4", "label": "Kai Kara", "images": ["K.jpg"], "category": "Kai Kara", "ufc": "kai-kara-france", "article": None},
        {"qid": "Q5", "label": "Not A Ufc Guy", "images": ["N.jpg"], "category": None, "ufc": None, "article": None},
    ]
    who = {"a": {"name": "Jon Jones", "qid": "Q1", "page": "Jon Jones"},          # by the article's item
           "b": {"name": "Ana Example", "qid": None, "page": None},             # by UFC athlete ID
           "c": {"name": "Bruno Silva", "qid": None, "page": None},             # two of them here: no guess
           "c2": {"name": "Bruno Silva", "qid": None, "page": None},
           "d": {"name": "Kai Kara", "qid": None, "page": None},                # unique name, item has a UFC ID
           "e": {"name": "Not A Ufc Guy", "qid": None, "page": None},           # name only, no UFC ID: no guess
           "f": {"name": "Someone Else", "qid": "Q999", "page": "Someone Else"}}
    m = R.wikidata_match(people, who)
    assert {k: v["qid"] for k, v in m.items()} == {"a": "Q1", "b": "Q2", "d": "Q4"}


def _photo(w, h, sharp=True):
    """A test photo: dark background, a skin-coloured head up and to the right, noisy if sharp."""
    from PIL import Image, ImageDraw, ImageFilter
    import numpy as np
    rng = np.random.default_rng(0)
    a = (rng.random((h, w, 3)) * 60 + 20).astype("uint8")
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    d.ellipse([int(w * .62), int(h * .12), int(w * .82), int(h * .32)], fill=(224, 172, 140))
    return im if sharp else im.filter(ImageFilter.GaussianBlur(4))


def test_analyse_finds_the_head_and_blur():
    a = R.analyse(_photo(600, 400))
    assert 62 <= a["fx"] <= 82 and 10 <= a["fy"] <= 32
    assert a["sharp"] > R.MIN_SHARP > R.analyse(_photo(600, 400, sharp=False))["sharp"]
    assert R.analyse(_photo(300, 300).convert("L").convert("RGB"))["fx"] == 50     # no skin colour: top centre


def test_analyse_ignores_raised_arms():
    """A fighter celebrating: arms up to the top corners, head in the middle. The face is found on the
    body's centre line, not at the hands."""
    from PIL import ImageDraw
    im = _photo(500, 500)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 500, 500], fill=(30, 30, 30))
    skin = (205, 150, 120)
    d.rectangle([150, 220, 330, 500], fill=skin)                  # torso
    d.ellipse([190, 110, 290, 230], fill=skin)                    # head, centre (240, 170)
    d.polygon([(150, 240), (175, 230), (70, 0), (30, 0)], fill=skin)    # left arm up
    d.polygon([(330, 240), (305, 230), (430, 0), (470, 0)], fill=skin)  # right arm up
    a = R.analyse(im)
    assert 40 <= a["fx"] <= 56 and 24 <= a["fy"] <= 40, a


def test_analyse_finds_dark_skin_under_coloured_light():
    """Dark skin with a yellow cast (measured on a real arena photo: hue about 40 degrees) is still
    found, and preferred over a smaller, lighter face of someone at the edge of the frame."""
    from PIL import ImageDraw
    im = _photo(500, 700)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 500, 700], fill=(25, 35, 80))                 # dark blue arena
    d.ellipse([110, 30, 310, 330], fill=(124, 109, 78))               # the fighter, centre (210, 180)
    d.rectangle([150, 300, 270, 380], fill=(110, 95, 68))             # neck
    d.ellipse([440, 140, 500, 230], fill=(220, 175, 150))             # someone behind, at the edge
    a = R.analyse(im)
    assert 32 <= a["fx"] <= 52 and 10 <= a["fy"] <= 32, a


def test_photos_choose_the_best_free_photo(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PHOTO_CACHE", tmp_path / "photo_cache.json")
    calls = []
    pages = {"A Fighter": {"page": "A Fighter", "description": "American mixed martial artist", "file": "Small.jpg", "qid": "QA"},
             "Same Name": {"page": "Same Name", "description": "American politician", "file": "P.jpg", "qid": "QP"},
             "Same Name (fighter)": {"page": "Same Name (fighter)", "description": "mixed martial artist", "file": "S.jpg", "qid": "QS"},
             "Blurry": {"page": "Blurry", "description": "mixed martial artist", "file": "Soft.jpg", "qid": None}}
    monkeypatch.setattr(R, "lookup_pages", lambda titles, refresh=False: calls.append(("wiki", sorted(titles))) or
                        {t: pages[t] for t in titles if t in pages})
    monkeypatch.setattr(R, "wikidata_people", lambda refresh=False: [
        {"qid": "QA", "label": "A Fighter", "images": ["Big.jpg"], "category": None, "ufc": None, "article": "A Fighter"},
        {"qid": "QC", "label": "Cat Person", "images": [], "category": "Cat Person", "ufc": "cat-person", "article": None}])
    info = {"Small.jpg": (300, 300, "CC BY 4.0"), "Big.jpg": (1200, 900, "CC BY-SA 4.0"), "S.jpg": (800, 1000, "CC0"),
            "Soft.jpg": (500, 700, "CC BY 2.0"), "Cat_Person_2019.jpg": (900, 1200, "CC BY 2.0"), "NoLicence.jpg": (900, 900, "")}
    monkeypatch.setattr(R, "file_info", lambda files, refresh=False: calls.append(("info", sorted(files))) or {
        f: {"w": info[f][0], "h": info[f][1], "mime": "image/jpeg", "artist": "Someone", "license": info[f][2],
            "license_url": ""} for f in files if f in info})
    monkeypatch.setattr(R, "category_files", lambda cat, refresh=False: ["NoLicence.jpg", "Cat_Person_2019.jpg"])
    monkeypatch.setattr(R, "_download", lambda url: calls.append(("img", url)) or _photo(400, 300, sharp="Soft" not in url))
    want = {"a": {"name": "A Fighter", "titles": ["A Fighter", "A Fighter (fighter)"]},
            "s": {"name": "Same Name", "titles": ["Same Name", "Same Name (fighter)"]},
            "b": {"name": "Blurry", "titles": ["Blurry"]},
            "c": {"name": "Cat Person", "titles": ["Cat Person", "Cat Person (fighter)"]},
            "z": {"name": "Nobody", "titles": ["Nobody", "Nobody (fighter)"]}}
    got = R.photos(want, dt.date(2026, 12, 10))
    assert got["a"]["photo"]["orig"].endswith("/Big.jpg")             # the lead image is too small: Wikidata's photo
    assert got["a"]["page"] == "A Fighter"
    assert got["s"]["photo"]["orig"].endswith("/S.jpg")               # the politician's page was skipped
    assert (got["s"]["photo"]["fx"], got["s"]["photo"]["fy"]) == (50, 25)   # large and upright: not downloaded
    assert not any("S.jpg" in c[1] for c in calls if c[0] == "img")
    assert got["b"]["photo"] is None and got["b"]["page"] == "Blurry"  # its only photo is blurry
    assert got["c"]["photo"]["orig"].endswith("/Cat_Person_2019.jpg")  # from the Commons category
    assert got["z"] == {"page": None, "photo": None}
    ph = got["a"]["photo"]
    assert 60 <= ph["fx"] <= 85 and ph["credit"] == "Someone" and ph["license"] == "CC BY-SA 4.0"
    # a second run asks nothing new: every lookup and check is in the cache
    calls.clear()
    assert R.photos(want, dt.date(2027, 1, 10)) == got
    assert [c for c in calls if c[0] != "wiki"] == [] and calls == []


def test_photos_stop_when_wikimedia_refuses(tmp_path, monkeypatch):
    """After MAX_REFUSED 'too many requests' answers nothing more is downloaded, champions and the
    roster first. A photo that could not be checked is shown for now only if it is large and not wide
    (framed from the top centre, marked pending); the rest are left out. The next run checks them."""
    monkeypatch.setattr(R, "PHOTO_CACHE", tmp_path / "photo_cache.json")
    monkeypatch.setattr(R, "MAX_REFUSED", 2)
    monkeypatch.setattr(R, "lookup_pages", lambda titles, refresh=False: {
        t: {"page": t, "description": "mixed martial artist", "file": f"{t}.jpg", "qid": None} for t in titles})
    monkeypatch.setattr(R, "wikidata_people", lambda refresh=False: [])
    size = {"u.jpg": (600, 800)}                                     # upright, 600 px: may wait for its check
    monkeypatch.setattr(R, "file_info", lambda files, refresh=False: {
        f: {"w": size.get(f, (900, 600))[0], "h": size.get(f, (900, 600))[1], "mime": "image/jpeg", "artist": "",
            "license": "CC0", "license_url": ""} for f in files})
    tries = []

    def refuse(url):
        tries.append(url)
        r = requests.Response()
        r.status_code = 429
        raise requests.HTTPError("429 Client Error: Too Many Requests", response=r)
    monkeypatch.setattr(R, "_download", refuse)
    want = {k: {"name": k, "titles": [k], "prio": 2} for k in "pqrsu"}
    want["s"].update(prio=0, frame=True)                             # the champion is tried first
    got = R.photos(want, dt.date(2026, 12, 10))
    assert len(tries) == 2 and "/s.jpg/" in tries[0]
    assert [k for k, v in got.items() if v["photo"]] == ["u"]
    assert (got["u"]["photo"]["fx"], got["u"]["photo"]["fy"]) == (50, 25)
    monkeypatch.setattr(R, "_download", lambda url: _photo(400, 300))   # next run: Wikimedia answers again
    got = R.photos(want, dt.date(2026, 12, 17))
    assert all(v["photo"] for v in got.values())
    assert got["u"]["photo"]["fx"] > 60                               # now checked: framed on the face
    assert "pending" not in json.loads(R.PHOTO_CACHE.read_text(encoding="utf-8"))["files"]["u.jpg"]


def test_photos_fall_back_to_a_small_or_soft_photo(tmp_path, monkeypatch):
    """A fighter whose photos all fail the size or sharpness rule gets the biggest one of at least
    SMALL_SIDE px and SMALL_SHARP sharpness, marked small. A wide one waits until it can be checked."""
    monkeypatch.setattr(R, "PHOTO_CACHE", tmp_path / "photo_cache.json")
    monkeypatch.setattr(R, "lookup_pages", lambda titles, refresh=False: {
        t: {"page": t, "description": "mixed martial artist", "file": f"{t}.jpg", "qid": None} for t in titles})
    monkeypatch.setattr(R, "wikidata_people", lambda refresh=False: [])
    size = {"small.jpg": (300, 400), "tiny.jpg": (150, 200), "soft.jpg": (500, 680), "mush.jpg": (500, 680),
            "wide.jpg": (300, 200)}
    monkeypatch.setattr(R, "file_info", lambda files, refresh=False: {
        f: {"w": size[f][0], "h": size[f][1], "mime": "image/jpeg", "artist": "", "license": "CC0",
            "license_url": ""} for f in files})
    sharp = {"soft": 30, "mush": 10}

    def download(url):                                               # only soft and mush can be read
        k = next((k for k in sharp if f"/{k}.jpg" in url), None)
        if k is None:
            r = requests.Response()
            r.status_code = 429
            raise requests.HTTPError("429 Client Error: Too Many Requests", response=r)
        return k
    monkeypatch.setattr(R, "_download", download)
    monkeypatch.setattr(R, "analyse", lambda k: {"sharp": sharp[k], "fx": 40, "fy": 20, "v": R.ANALYSIS_V})
    monkeypatch.setattr(R, "MAX_REFUSED", 99)
    got = R.photos({k: {"name": k, "titles": [k]} for k in ["small", "tiny", "soft", "mush", "wide"]},
                   dt.date(2026, 12, 11))
    p = {k: v["photo"] for k, v in got.items()}
    assert p["small"]["small"] and (p["small"]["fx"], p["small"]["fy"]) == (50, 25)   # not checked yet: top centre
    assert p["soft"]["small"] and (p["soft"]["fx"], p["soft"]["fy"]) == (40, 20)
    assert p["tiny"] is None and p["mush"] is None and p["wide"] is None


def test_photos_use_espn_only_without_a_free_photo(tmp_path, monkeypatch):
    """A fighter with no free photo gets ESPN's headshot if Wikidata lists their ESPN fighter ID;
    a free photo always comes first."""
    monkeypatch.setattr(R, "PHOTO_CACHE", tmp_path / "photo_cache.json")
    monkeypatch.setattr(R, "lookup_pages", lambda titles, refresh=False: {})
    monkeypatch.setattr(R, "wikidata_people", lambda refresh=False: [
        {"qid": "Q1", "label": "Free Photo", "images": ["F.jpg"], "category": None, "espn": "111", "ufc": "free-photo", "article": None},
        {"qid": "Q2", "label": "No Photo", "images": [], "category": None, "espn": "222", "ufc": "no-photo", "article": None}])
    monkeypatch.setattr(R, "file_info", lambda files, refresh=False: {
        f: {"w": 800, "h": 1000, "mime": "image/jpeg", "artist": "A", "license": "CC0", "license_url": ""} for f in files})
    got = R.photos({k: {"name": n, "titles": [n]} for k, n in [("f", "Free Photo"), ("n", "No Photo"), ("z", "Nobody")]},
                   dt.date(2026, 12, 11))
    assert got["f"]["photo"]["orig"].endswith("/F.jpg") and "espn" not in got["f"]["photo"]
    assert got["n"]["photo"]["espn"] == "https://a.espncdn.com/i/headshots/mma/players/full/222.png"
    assert got["n"]["photo"]["credit"] == "ESPN" and got["n"]["photo"]["file_page"].endswith("/id/222")
    assert got["z"]["photo"] is None


def test_read_overrides(tmp_path):
    f = tmp_path / "o.csv"
    f.write_text("fighter,commons_file,fx,fy,note\nJosé Aldo,File:Jose Aldo 2019.jpg,,,x\nBruno Silva,B.jpg,,,two of them\n"
                 "id9,Other.jpg,,,by id\nNobody,N.jpg,,,\nFace Only,,55,20,the check picks the curtains\n", encoding="utf-8")
    want = {"id1": {"name": "Jose Aldo"}, "id2": {"name": "Bruno Silva"}, "id3": {"name": "Bruno Silva"},
            "id9": {"name": "Some One"}, "id4": {"name": "Face Only"}}
    assert R.read_overrides(want, f) == {"id1": {"file": "Jose_Aldo_2019.jpg", "fx": None, "fy": None},
                                         "id9": {"file": "Other.jpg", "fx": None, "fy": None},
                                         "id4": {"file": None, "fx": 55, "fy": 20}}
    assert R.read_overrides(want, tmp_path / "missing.csv") == {}
    old = tmp_path / "old.csv"                                         # the first version had no fx, fy columns
    old.write_text("fighter,commons_file,note\nid9,Other.jpg,\n", encoding="utf-8")
    assert R.read_overrides(want, old) == {"id9": {"file": "Other.jpg", "fx": None, "fy": None}}


def test_photos_use_a_face_position_set_by_hand(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PHOTO_CACHE", tmp_path / "photo_cache.json")
    monkeypatch.setattr(R, "lookup_pages", lambda titles, refresh=False: {
        t: {"page": t, "description": "mixed martial artist", "file": "Lead.jpg", "qid": None} for t in titles})
    monkeypatch.setattr(R, "wikidata_people", lambda refresh=False: [])
    monkeypatch.setattr(R, "file_info", lambda files, refresh=False: {
        f: {"w": 900, "h": 600, "mime": "image/jpeg", "artist": "", "license": "" if f == "Other.jpg" else "CC0",
            "license_url": ""} for f in files})
    monkeypatch.setattr(R, "_download", lambda url: _photo(400, 300))
    monkeypatch.setattr(R, "read_overrides", lambda wanted: {"g": {"file": None, "fx": 55, "fy": 20},
                                                             "h": {"file": "Other.jpg", "fx": 10, "fy": 10}})
    got = R.photos({"g": {"name": "G", "titles": ["G"]}, "h": {"name": "H", "titles": ["H"]}}, dt.date(2026, 12, 10))
    assert (got["g"]["photo"]["fx"], got["g"]["photo"]["fy"]) == (55, 20)
    assert got["h"]["photo"]["fx"] > 60          # set for Other.jpg, which has no free licence: the lead photo is used, framed by its check


def test_build_on_the_real_tables(monkeypatch):
    """The whole build without the network: every fighter with a UFC bout is in, champions and the
    roster are matched to ufcstats IDs, and the output is plain JSON (no NaN)."""
    monkeypatch.setattr(R.upcoming, "wiki_page", lambda title, refresh=False: (R.ROSTER_PAGE, PAGE))
    monkeypatch.setattr(R, "photos", lambda want, today, refresh=False: {})
    d = R.build(today=dt.date(2026, 12, 10))
    fights = pd.read_parquet(R.PROCESSED / "fights.parquet")
    ids = {f["id"] for f in d["fighters"]}
    assert set(fights.red_id) | set(fights.blue_id) <= ids
    by = {f["name"]: f for f in d["fighters"]}
    assert by["Carlos Ulberg"]["champion"] == "Light Heavyweight" and by["Carlos Ulberg"]["active"]
    assert by["Derrick Lewis"]["active"] and by["Derrick Lewis"]["division"] == "Heavyweight"
    assert not by["Anderson Silva"]["active"] and by["Anderson Silva"]["record"]
    assert by["Zzyzx Newfighter"]["record"] is None                   # on the roster, no UFC bout yet
    assert [c["division"] for c in d["champions"]][0] == "Light Heavyweight"
    w, l, dr = map(int, by["Derrick Lewis"]["record"].split("-"))
    assert w + l + dr <= by["Derrick Lewis"]["ufc_fights"]
    text = json.dumps(d, allow_nan=False)                             # raises on NaN / infinity
    assert "NaN" not in text
    for f in d["fighters"]:
        for k in ("sig_acc_pct", "td_def_pct"):
            assert f[k] is None or 0 <= f[k] <= 100, (f["name"], k)
