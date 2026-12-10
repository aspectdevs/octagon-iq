"""Live track record: the predictions saved before each fight, graded against what happened.

Usage:  python -m src.live      (also run by src.export; writes reports/live_record.md)

The backtest (src/evaluate.py) replays old fights. This is the other check: every weekly run
saves its predictions to data/prediction_log.csv before the fights happen, and the file is
committed to git, so the date of every prediction is on public record. Once a fight has a
result (from ufcstats, or from Wikipedia via src/backfill.py), its prediction is graded here.

Rules:
- For each bout, the prediction graded is the LAST one saved before fight day (saved on an
  earlier calendar date, UTC). A prediction saved on fight day itself is never graded.
- A bout is found by date (within a day of the event date) and fighter IDs. A fighter who had no
  ufcstats profile has a temporary "new-..." ID, which changes once ufcstats adds them, so if
  only one ID matches, the other fighter must match by name.
- Only bouts with a winner are graded. Draws and no contests are listed, not graded. A bout
  with no result although its event has results was cancelled or changed, and is listed too.
- The pick is the fighter the model gave 50% or more. Log loss = average of -ln(chance given to
  the winner); a coin flip scores 0.693. Market = BestFightOdds consensus with the bookmakers'
  margin removed, on the bouts that had odds. Analysis only, not betting advice.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd

from .config import DATA, PROCESSED, REPORTS
from .odds import name_key, name_sim, no_vig
from .upcoming import same_person

LOG = DATA / "prediction_log.csv"
NAME_MATCH = 0.90


def last_before_fight(log: pd.DataFrame) -> pd.DataFrame:
    """One row per bout: the latest prediction saved on a date before the event date."""
    log = log.copy()
    for c in ("p_red", "odds_red", "odds_blue"):
        log[c] = pd.to_numeric(log[c], errors="coerce")
    log["pair"] = ["|".join(sorted((r, b))) for r, b in zip(log.red_id, log.blue_id)]
    pre = log[log.generated_at.str[:10] < log.event_date]
    return pre.sort_values("generated_at", kind="stable").drop_duplicates(["event_date", "pair"], keep="last") \
              .reset_index(drop=True)


def _same_name(a: str, b: str) -> bool:
    return same_person(a, b) or name_sim(name_key(a), name_key(b)) >= NAME_MATCH


def find_result(p, fights: pd.DataFrame) -> dict:
    """What happened in predicted bout p: status, and the winner as the prediction's corner."""
    d = pd.Timestamp(p.event_date)
    near = fights[(fights.date - d).dt.days.abs() <= 1]
    if near.empty:
        return {"status": "pending"}
    ids = {p.red_id, p.blue_id}
    hit = near[near.red_id.isin(ids) & near.blue_id.isin(ids)]
    if hit.empty:                                    # one ID matches; the other fighter must match by name
        cand = []
        for _, f in near.iterrows():
            for side, other in (("red", "blue"), ("blue", "red")):
                if f[f"{side}_id"] in ids:
                    known = "red" if f[f"{side}_id"] == p.red_id else "blue"
                    unknown = "blue" if known == "red" else "red"
                    if _same_name(getattr(p, f"{unknown}_name"), f[f"{other}_name"]):
                        cand.append(f)
        hit = pd.DataFrame(cand)
    if len(hit) != 1:
        return {"status": "not found"}
    f = hit.iloc[0]
    # which corner of the prediction is the fight table's red corner?
    if f.red_id == p.red_id or f.blue_id == p.blue_id:
        corner = {"red": "red", "blue": "blue"}
    else:
        corner = {"red": "blue", "blue": "red"}
    out = {"fight_id": f.fight_id, "method": f.method_raw if isinstance(f.method_raw, str) else f.method,
           "source": "Wikipedia" if str(f.fight_id).startswith("wiki-") else "ufcstats"}
    if f.result in ("red", "blue"):
        return {**out, "status": "graded", "winner": corner[f.result]}
    return {**out, "status": "draw" if f.result == "draw" else "no contest"}


def _log_loss(p: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p, 1e-12, 1.0))))


def grade(fights: pd.DataFrame | None = None, log: pd.DataFrame | None = None) -> dict:
    """The live record: summary numbers and every logged bout, newest event first."""
    if fights is None:
        fights = pd.read_parquet(PROCESSED / "fights.parquet")
    if log is None:
        log = pd.read_csv(LOG, dtype=str) if LOG.exists() else pd.DataFrame(
            columns=["generated_at", "event", "event_date", "red_id", "blue_id", "red_name", "blue_name", "p_red",
                     "odds_red", "odds_blue"])
    preds = last_before_fight(log)
    rows = []
    for p in preds.itertuples():
        r = find_result(p, fights)
        pm = None
        if not (math.isnan(p.odds_red) or math.isnan(p.odds_blue)):
            pm = round(float(no_vig(p.odds_red, p.odds_blue)[0]), 4)
        pick = "red" if p.p_red >= 0.5 else "blue"
        row = {"event": p.event, "date": p.event_date, "red_id": p.red_id, "blue_id": p.blue_id,
               "red_name": p.red_name, "blue_name": p.blue_name, "p_red": round(float(p.p_red), 4), "p_market": pm,
               "predicted_at": p.generated_at, "pick": pick, "status": r["status"], "winner": r.get("winner"),
               "method": r.get("method"), "source": r.get("source"),
               "correct": (pick == r["winner"]) if r["status"] == "graded" else None}
        if pm is not None and r["status"] == "graded":
            row["market_correct"] = ("red" if pm >= 0.5 else "blue") == r["winner"]
        rows.append(row)
    g = [r for r in rows if r["status"] == "graded"]
    p_win = np.array([r["p_red"] if r["winner"] == "red" else 1 - r["p_red"] for r in g])
    y = np.array([1.0 if r["winner"] == "red" else 0.0 for r in g])
    out = {"what": "Live record: for every bout, the last prediction saved before fight day, graded against the "
                   "result. These bouts happened after the model was built, so nothing about them could leak into it.",
           "rule": "Picks are the fighter given 50% or more. Draws and no contests are not graded. Market = "
                   "BestFightOdds consensus with the margin removed, on bouts with odds. Analysis only, not betting advice.",
           "first_prediction": str(log.generated_at.min())[:10] if len(log) else None,
           "graded": len(g), "correct": int(sum(r["correct"] for r in g)),
           "accuracy": round(float(np.mean([r["correct"] for r in g])), 4) if g else None,
           "log_loss": round(_log_loss(p_win), 4) if g else None,
           "brier": round(float(np.mean((np.array([r["p_red"] for r in g]) - y) ** 2)), 4) if g else None,
           "no_winner": sum(r["status"] in ("draw", "no contest") for r in rows),
           "not_found": sum(r["status"] == "not found" for r in rows), "market": None}
    gm = [r for r in g if r["p_market"] is not None]
    if gm:
        pmw = np.array([r["p_market"] if r["winner"] == "red" else 1 - r["p_market"] for r in gm])
        pw = np.array([r["p_red"] if r["winner"] == "red" else 1 - r["p_red"] for r in gm])
        out["market"] = {"n": len(gm), "correct": int(sum(r["market_correct"] for r in gm)),
                         "accuracy": round(float(np.mean([r["market_correct"] for r in gm])), 4),
                         "log_loss": round(_log_loss(pmw), 4),
                         "model_correct": int(sum(r["correct"] for r in gm)),
                         "model_accuracy": round(float(np.mean([r["correct"] for r in gm])), 4),
                         "model_log_loss": round(_log_loss(pw), 4)}
    events = {}
    for r in rows:
        events.setdefault((r["date"], r["event"]), []).append(r)
    out["events"] = [{"date": d, "event": e, "status": "pending" if all(b["status"] == "pending" for b in bs) else "graded",
                      "bouts": bs} for (d, e), bs in sorted(events.items(), key=lambda kv: kv[0][0], reverse=True)]
    return out


def write_report(rec: dict) -> None:
    L = ["# Live record", "", "Generated by `python -m src.live` / `python -m src.export`.", "", rec["what"], "",
         rec["rule"], ""]
    if rec["graded"]:
        L.append(f"**{rec['correct']} of {rec['graded']} winners picked ({100 * rec['accuracy']:.1f}%)**, log loss "
                 f"{rec['log_loss']:.3f} (coin flip 0.693), Brier {rec['brier']:.3f}.")
        if rec["market"]:
            m = rec["market"]
            L.append(f"On the {m['n']} graded bouts with odds: model {m['model_correct']} right "
                     f"(log loss {m['model_log_loss']:.3f}), market {m['correct']} right (log loss {m['log_loss']:.3f}).")
    else:
        L.append("No graded bouts yet.")
    L.append("")
    for e in rec["events"]:
        L += [f"## {e['event']} ({e['date']})", "",
              "| Red | Blue | Model P(red) | Market P(red) | Saved | Result | Pick right? |", "|---|---|---|---|---|---|---|"]
        for b in e["bouts"]:
            res = {"graded": f"{b[b['winner'] + '_name']} won ({b['method']}, {b['source']})" if b["winner"] else "",
                   "pending": "not fought yet / no result yet", "draw": "draw", "no contest": "no contest",
                   "not found": "no result found (cancelled or changed?)"}[b["status"]]
            mk = f"{100 * b['p_market']:.0f}%" if b["p_market"] is not None else "—"
            ok = {True: "yes", False: "no", None: ""}[b["correct"]]
            L.append(f"| {b['red_name']} | {b['blue_name']} | {100 * b['p_red']:.0f}% | {mk} | {b['predicted_at'][:10]} | "
                     f"{res} | {ok} |")
        L.append("")
    (REPORTS / "live_record.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    rec = grade()
    write_report(rec)
    print(f"Live record: {rec['graded']} graded ({rec['correct']} right), "
          f"{sum(1 for e in rec['events'] if e['status'] == 'pending')} event(s) waiting for results.")


if __name__ == "__main__":
    main()
