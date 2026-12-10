"""Betting odds: download, convert to fair probabilities, and attach to our bouts.

Usage:  python -m src.odds [--refresh]

Analysis only, not betting advice. Odds are used for one thing: as a benchmark.
The betting market is the strongest public forecaster of fights, so scoring its
probabilities the same way as ours tells us how good our model really is.

Source: the Ultimate UFC Dataset (see config.ODDS_URL). It has American moneyline
odds for both fighters (plus KO/submission/decision prop odds) from 2010 on. It
does not document at what time before the fight the odds were taken.

The odds file has fighter names but no ufcstats IDs, so this is the one place we
match by name: same date (+/- 1 day), both names similar, best pairing wins. From
here on every bout is keyed by our fight_id and fighters by their ufcstats ID.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import requests

from .config import ODDS_URL, PROCESSED, RAW_ODDS, REPORTS, USER_AGENT

ODDS_FILE = RAW_ODDS / "ufc-master.csv"
MIN_NAME_SIM = 0.75          # both fighters' names must be at least this similar ...
EXACT_SIM, LOOSE_SIM = 0.95, 0.5   # ... or one (near-)exact and the other loosely similar (name changes:
                                   # 'Bobby Green' -> 'King Green', 'Tecia Torres' -> 'Tecia Pennington')
METHOD_ODDS = {"ko": ("r_ko_odds", "b_ko_odds"), "sub": ("r_sub_odds", "b_sub_odds"),
               "dec": ("r_dec_odds", "b_dec_odds")}


# --------------------------------------------------------------------------
# Odds arithmetic
# --------------------------------------------------------------------------
def implied_prob(american) -> np.ndarray:
    """American odds -> the bookmaker's implied probability (still includes their margin).

    -150 means 'bet 150 to win 100'  -> 150 / 250 = 60%
    +130 means 'bet 100 to win 130'  -> 100 / 230 = 43.5%
    """
    o = np.asarray(american, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))


def no_vig(odds_red, odds_blue) -> tuple[np.ndarray, np.ndarray]:
    """Fair P(red wins) after removing the bookmaker's margin, plus that margin.

    The two implied probabilities add up to more than 100% (60% + 43.5% = 103.5%);
    the extra 3.5% is the bookmaker's cut ('vig'). Dividing each by the total
    spreads the cut proportionally: 60 / 103.5 = 58.0% red, 42.0% blue.
    """
    pr, pb = implied_prob(odds_red), implied_prob(odds_blue)
    total = pr + pb
    return pr / total, total - 1.0


# --------------------------------------------------------------------------
# Download + load
# --------------------------------------------------------------------------
def download(force: bool = False) -> None:
    RAW_ODDS.mkdir(parents=True, exist_ok=True)
    if ODDS_FILE.exists() and not force:
        print(f"Odds file already in {ODDS_FILE} (use --refresh to re-download).")
        return
    print(f"Downloading {ODDS_URL}")
    r = requests.get(ODDS_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    ODDS_FILE.write_bytes(r.content)
    meta = {"source": ODDS_URL, "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    (RAW_ODDS / "_download.json").write_text(json.dumps(meta, indent=2))


def load_odds() -> pd.DataFrame:
    d = pd.read_csv(ODDS_FILE)
    d["date"] = pd.to_datetime(d.date)
    keep = ["date", "R_fighter", "B_fighter", "R_odds", "B_odds", "Winner"] + [c for p in METHOD_ODDS.values() for c in p]
    return d[keep].reset_index(drop=True)


# --------------------------------------------------------------------------
# Name matching
# --------------------------------------------------------------------------
def name_key(s) -> str:
    """'José  Aldo Jr.' -> 'jose aldo jr' : no accents, lower case, letters and spaces only."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def name_sim(a: str, b: str) -> float:
    """Similarity of two name keys, 0..1. Word order doesn't matter ('Kim Dong Hyun' = 'Dong Hyun Kim')."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    plain = SequenceMatcher(None, a, b).ratio()
    ordered = SequenceMatcher(None, " ".join(sorted(a.split())), " ".join(sorted(b.split()))).ratio()
    return max(plain, ordered)


def match_to_fights(odds: pd.DataFrame, fights: pd.DataFrame, fighters: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach each odds row to one of our bouts. Returns (matched, unmatched odds rows).

    matched has one row per fight_id with the odds turned to face OUR red corner:
    odds_red is always the price on fights.red_id.
    """
    names = {}
    for f in fighters.itertuples():
        names[f.fighter_id] = {name_key(n) for n in (f.name, f.alt_name) if isinstance(n, str) and n}
    for f in fights.itertuples():   # also the names printed on the bout itself
        names.setdefault(f.red_id, set()).add(name_key(f.red_name))
        names.setdefault(f.blue_id, set()).add(name_key(f.blue_name))

    def sim(raw, fid):
        k = name_key(raw)
        return max((name_sim(k, n) for n in names.get(fid, ())), default=0.0)

    by_date = {d: g for d, g in fights.groupby(fights.date.dt.date)}
    one = dt.timedelta(days=1)
    cands = []
    for i, o in odds.iterrows():
        day = o["date"].date()
        pool = [by_date[d] for d in (day, day - one, day + one) if d in by_date]
        for g in pool:
            for f in g.itertuples():
                direct = (sim(o.R_fighter, f.red_id), sim(o.B_fighter, f.blue_id))
                swap = (sim(o.R_fighter, f.blue_id), sim(o.B_fighter, f.red_id))
                for pair, swapped in ((direct, False), (swap, True)):
                    if min(pair) >= MIN_NAME_SIM or (max(pair) >= EXACT_SIM and min(pair) >= LOOSE_SIM):
                        cands.append((sum(pair), min(pair), i, f.fight_id, swapped))
    # greedy: best-scoring pairs first; each odds row and each bout used once
    cands.sort(key=lambda c: (-c[0], -c[1]))
    used_o, used_f, rows = set(), set(), []
    for score, worst, i, fid, swapped in cands:
        if i in used_o or fid in used_f:
            continue
        used_o.add(i); used_f.add(fid)
        o = odds.loc[i]
        r, b = ("B", "R") if swapped else ("R", "B")
        row = {"fight_id": fid, "odds_row": i, "swapped": swapped, "name_sim": worst,
               "odds_red": o[f"{r}_odds"], "odds_blue": o[f"{b}_odds"],
               "odds_winner": {"Red": r, "Blue": b}.get(o.Winner, o.Winner)}   # their Red = R_fighter
        for m, (rc, bc) in METHOD_ODDS.items():
            row[f"odds_red_{m}"] = o[bc if swapped else rc]
            row[f"odds_blue_{m}"] = o[rc if swapped else bc]
        rows.append(row)
    matched = pd.DataFrame(rows)
    matched["odds_winner"] = matched.odds_winner.map({"R": "red", "B": "blue"}).fillna(matched.odds_winner.str.lower())
    unmatched = odds.drop(index=list(used_o))
    return matched, unmatched


def build() -> pd.DataFrame:
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    fighters = pd.read_parquet(PROCESSED / "fighters.parquet")
    odds = load_odds()
    matched, unmatched = match_to_fights(odds, fights, fighters)
    out = matched.merge(fights[["fight_id", "date", "red_id", "blue_id", "red_name", "blue_name", "result"]], on="fight_id")
    out["p_red_market"], out["overround"] = no_vig(out.odds_red, out.odds_blue)
    out.loc[out.odds_red.isna() | out.odds_blue.isna(), ["p_red_market", "overround"]] = np.nan
    out["winner_agrees"] = np.where(out.result.isin(["red", "blue"]), out.odds_winner == out.result, np.nan)
    out = out.sort_values(["date", "fight_id"]).reset_index(drop=True)
    out.to_parquet(PROCESSED / "odds_matched.parquet", index=False)
    write_report(odds, out, unmatched, fights)
    return out


def write_report(odds, out, unmatched, fights) -> None:
    yr = lambda s: s.dt.year
    t = pd.DataFrame({
        "odds rows": odds.groupby(yr(odds.date)).size(),
        "matched": out.groupby(yr(out.date)).size(),
        "with both prices": out[out.p_red_market.notna()].groupby(yr(out.date)).size(),
        "our bouts": fights[fights.date >= odds.date.min()].groupby(yr(fights.date)).size(),
    }).fillna(0).astype(int)
    dis = out[out.winner_agrees == 0]
    L = ["# Odds matching", "", "Generated by `python -m src.odds`. Analysis only, not betting advice.", "",
         f"Source: Ultimate UFC Dataset ({ODDS_URL}). American moneyline odds for both fighters; the dataset "
         "does not say how long before each fight they were recorded. Median bookmaker margin (overround) "
         f"{out.overround.median():.1%}, which is typical of a single sportsbook's line.", "",
         f"Matched {len(out):,} of {len(odds):,} odds rows ({len(out) / len(odds):.1%}) to our bouts by date (+/- 1 day) "
         f"and name similarity (both names >= {MIN_NAME_SIM}, or one >= {EXACT_SIM} and the other >= {LOOSE_SIM}). {int(out.swapped.sum())} had the corners the other "
         "way round and were flipped to face our red corner.", "",
         f"Check: the odds file's winner agrees with ours in {(out.winner_agrees == 1).sum():,} of "
         f"{out.winner_agrees.notna().sum():,} decided bouts ({len(dis)} disagree"
         + (": " + "; ".join(f"{r.date.date()} {r.red_name} vs {r.blue_name}" for r in dis.head(10).itertuples()) if len(dis) else "")
         + ").", "", "| Year | Odds rows | Matched | With both prices | Our bouts |", "|---|---|---|---|---|"]
    L += [f"| {y} | {r['odds rows']} | {r.matched} | {r['with both prices']} | {r['our bouts']} |" for y, r in t.iterrows()]
    if len(unmatched):
        L += ["", f"Unmatched odds rows ({len(unmatched)}), first 15:", ""]
        L += [f"- {r.date.date()} {r.R_fighter} vs {r.B_fighter}" for r in unmatched.head(15).itertuples()]
    weak = out.nsmallest(8, "name_sim")
    L += ["", "Weakest accepted name matches (check these by eye):", ""]
    fx = pd.read_parquet(PROCESSED / "fights.parquet").set_index("fight_id")
    odds_src = load_odds()
    for r in weak.itertuples():
        o = odds_src.loc[r.odds_row]
        L.append(f"- {r.date.date()}: odds file '{o.R_fighter}' vs '{o.B_fighter}' -> ours '{r.red_name}' vs "
                 f"'{r.blue_name}' (similarity {r.name_sim:.2f})")
    (REPORTS / "odds_matching.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download the odds file")
    a = ap.parse_args()
    download(force=a.refresh)
    build()


if __name__ == "__main__":
    main()
