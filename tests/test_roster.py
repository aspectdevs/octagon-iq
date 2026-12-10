"""src/roster.py: every UFC fighter for the Fighters page (roster, champions, photos, career numbers)."""
import datetime as dt
import json

import pandas as pd
import pytest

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


def test_photos_rules_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PHOTO_CACHE", tmp_path / "photo_cache.json")
    asked = []

    def fake_pages(titles, refresh=False):
        asked.append(list(titles))
        db = {"A Fighter": {"page": "A Fighter", "description": "American mixed martial artist",
                            "thumb": "https://upload.wikimedia.org/a.jpg", "file": "A.jpg"},
              "Same Name": {"page": "Same Name", "description": "American politician",       # wrong person
                            "thumb": "https://upload.wikimedia.org/p.jpg", "file": "P.jpg"},
              "Same Name (fighter)": {"page": "Same Name (fighter)", "description": "Brazilian mixed martial artist",
                                      "thumb": "https://upload.wikimedia.org/s.jpg", "file": "S.jpg"},
              "No Licence": {"page": "No Licence", "description": "mixed martial artist",
                             "thumb": "https://upload.wikimedia.org/n.jpg", "file": "N.jpg"},
              "No Photo": {"page": "No Photo", "description": "mixed martial artist", "thumb": None, "file": None}}
        return {t: db[t] for t in titles if t in db}

    monkeypatch.setattr(R, "lookup_pages", fake_pages)
    monkeypatch.setattr(R, "credits", lambda files, refresh=False: {
        f: {"artist": "Someone", "license": "" if f == "N.jpg" else "CC BY 4.0", "license_url": ""} for f in files})
    want = {"a": ["A Fighter", "A Fighter (fighter)"], "s": ["Same Name", "Same Name (fighter)"],
            "n": ["No Licence"], "x": ["No Photo"], "z": ["Nobody", "Nobody (fighter)"]}
    got = R.photos(want, dt.date(2026, 12, 10))
    assert got["a"]["photo"]["src"].endswith("a.jpg") and got["a"]["page"] == "A Fighter"
    assert got["s"]["photo"]["src"].endswith("s.jpg")              # the politician's page was skipped
    assert got["n"]["photo"] is None                                 # no licence -> no photo
    assert got["x"]["photo"] is None and got["x"]["page"] == "No Photo"
    assert got["z"]["photo"] is None and got["z"]["page"] is None
    # second choices are asked only when the first isn't a fighter's page
    assert sorted(asked[1]) == ["Nobody (fighter)", "Same Name (fighter)"]
    # a second run within PHOTO_RECHECK_DAYS asks nothing; after it, everything is checked again
    asked.clear()
    R.photos(want, dt.date(2027, 1, 10))
    assert asked == []
    R.photos(want, dt.date(2027, 6, 1))
    assert asked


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
