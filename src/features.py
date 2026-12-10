"""Step 3: pre-fight features.

Usage:  python -m src.features

The golden rule: every feature for a bout uses ONLY bouts that happened
before it (earlier date, or earlier on the same card). Nothing about the
bout itself - its result, its stats - and nothing after it, ever.

How we guarantee it: each fighter's bouts are lined up in time order, and
every feature for bout i is built from running totals over bouts 0..i-1
(totals that stop just before the current row). tests/test_features.py
proves it two ways: (1) deleting every later fight changes nothing, and
(2) scrambling a bout's own result and stats doesn't change that bout's features.

Writes to data/processed/:
    fighter_features.parquet  one row per fighter per bout: that fighter's pre-fight profile
    model_table.parquet       two rows per bout (one from each fighter's side), with
                              a_* (this fighter), b_* (opponent), d_* = a - b, and the label
and reports/features_report.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import PROCESSED, REPORTS, TEST_START, TUNE_START, VALID_START
from .elo import EloParams, replay

EWM_HALFLIFE = 3.0   # exponentially weighted form: a fight 3 bouts ago counts half as much as the last one

# Per-fight counts we accumulate. 'minutes' and 'ctrl_seconds' are 0 for bouts
# without round-by-round stats, so those bouts add nothing to any rate.
SUM_COLS = ["minutes", "ctrl_seconds", "kd", "sig_landed", "sig_att", "td_landed", "td_att",
            "sub_att", "ctrl_s", "opp_sig_landed", "opp_sig_att", "opp_td_landed", "opp_td_att"]

# rate name -> (numerator, denominator, scale, report as 1 - ratio?)
RATES = {
    "slpm": ("sig_landed", "minutes", 1, False),          # sig. strikes landed per minute
    "sapm": ("opp_sig_landed", "minutes", 1, False),      # sig. strikes absorbed per minute
    "str_acc": ("sig_landed", "sig_att", 1, False),       # striking accuracy
    "str_def": ("opp_sig_landed", "opp_sig_att", 1, True),  # striking defense = 1 - opponents' accuracy
    "td15": ("td_landed", "minutes", 15, False),          # takedowns per 15 min
    "td_acc": ("td_landed", "td_att", 1, False),          # takedown accuracy
    "td_def": ("opp_td_landed", "opp_td_att", 1, True),   # takedown defense
    "sub15": ("sub_att", "minutes", 15, False),           # submission attempts per 15 min
    "ctrl_share": ("ctrl_s", "ctrl_seconds", 1, False),   # share of fight time spent in control
    "kd15": ("kd", "minutes", 15, False),                 # knockdowns per 15 min
}
WINDOWS = ["car", "l3", "l5", "ewm"]   # career, last 3, last 5, exponentially weighted

RECORD_COLS = ["win", "loss", "draw", "nc", "ko_win", "sub_win", "dec_win", "ko_loss", "sub_loss"]


# --------------------------------------------------------------------------
# 1. One row per fighter per bout, in time order
# --------------------------------------------------------------------------
def appearances(fights: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    cols = ["fight_id", "date", "bout_seq", "result", "method", "fight_seconds"]
    red = fights[cols].assign(fighter_id=fights.red_id.values, opponent_id=fights.blue_id.values, corner="red")
    blue = fights[cols].assign(fighter_id=fights.blue_id.values, opponent_id=fights.red_id.values, corner="blue")
    a = pd.concat([red, blue], ignore_index=True)

    own_cols = ["kd", "sig_landed", "sig_att", "td_landed", "td_att", "sub_att", "ctrl_s"]
    own = stats[["fight_id", "fighter_id"] + own_cols]
    opp = stats[["fight_id", "fighter_id", "sig_landed", "sig_att", "td_landed", "td_att"]].rename(columns={
        "fighter_id": "opponent_id", "sig_landed": "opp_sig_landed", "sig_att": "opp_sig_att",
        "td_landed": "opp_td_landed", "td_att": "opp_td_att"})
    a = a.merge(own, on=["fight_id", "fighter_id"], how="left").merge(opp, on=["fight_id", "opponent_id"], how="left")

    has = a.sig_landed.notna() & a.opp_sig_landed.notna()
    a["has_stats"] = has
    a["minutes"] = np.where(has, a.fight_seconds / 60.0, 0.0)
    a["ctrl_seconds"] = np.where(has & a.ctrl_s.notna(), a.fight_seconds, 0.0)
    for c in ["kd", "sig_landed", "sig_att", "td_landed", "td_att", "sub_att", "ctrl_s",
              "opp_sig_landed", "opp_sig_att", "opp_td_landed", "opp_td_att"]:
        a[c] = np.where(has, a[c].fillna(0.0), 0.0)

    won = a.result == a.corner
    lost = a.result.isin(["red", "blue"]) & ~won
    a["win"], a["loss"] = won.astype(float), lost.astype(float)
    a["draw"], a["nc"] = (a.result == "draw").astype(float), (a.result == "nc").astype(float)
    a["ko_win"] = (won & (a.method == "KO/TKO")).astype(float)
    a["sub_win"] = (won & (a.method == "Submission")).astype(float)
    a["dec_win"] = (won & (a.method == "Decision")).astype(float)
    a["ko_loss"] = (lost & (a.method == "KO/TKO")).astype(float)
    a["sub_loss"] = (lost & (a.method == "Submission")).astype(float)
    return a.sort_values(["fighter_id", "date", "bout_seq", "fight_id"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Running totals that stop just before the current bout
# --------------------------------------------------------------------------
def _prior_sums(a: pd.DataFrame, cols: list[str]) -> dict[str, pd.DataFrame]:
    """Sums over each fighter's earlier bouts: all of them, the last 3, the last 5."""
    fid = a.fighter_id
    cs = a[cols].groupby(fid).cumsum()                     # includes the current bout
    upto_prev = cs.groupby(fid).shift(1).fillna(0.0)       # bouts 0..i-1
    out = {"car": upto_prev}
    for n in (3, 5):
        out[f"l{n}"] = upto_prev - cs.groupby(fid).shift(n + 1).fillna(0.0)   # bouts i-n..i-1
    return out


def _prior_ewm_and_streaks(a: pd.DataFrame, cols: list[str], halflife: float):
    """Exponentially weighted sums of earlier bouts, plus current win/loss streaks.

    Walks through each fighter's bouts in order. The value recorded for bout i
    is taken BEFORE bout i is added in, so a bout never sees itself.
    """
    decay = 0.5 ** (1.0 / halflife)
    X = a[cols].to_numpy(float)
    fid = a.fighter_id.to_numpy()
    result = np.where(a.win == 1, 1, np.where(a.loss == 1, -1, np.where(a.draw == 1, 0, 9)))
    ewm = np.zeros_like(X)
    ws = np.zeros(len(a)); ls = np.zeros(len(a))
    S = np.zeros(X.shape[1]); w = l = 0; prev = None
    for i in range(len(X)):
        if fid[i] != prev:
            S[:] = 0.0; w = l = 0; prev = fid[i]
        ewm[i] = S; ws[i] = w; ls[i] = l                   # record first ...
        S = decay * S + X[i]                               # ... then add this bout
        if result[i] == 1:
            w, l = w + 1, 0
        elif result[i] == -1:
            w, l = 0, l + 1
        elif result[i] == 0:
            w = l = 0                                      # a draw ends both streaks; no contests don't count
    return pd.DataFrame(ewm, columns=cols, index=a.index), ws, ls


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den).where(den > 0)


# --------------------------------------------------------------------------
# 3. Each fighter's pre-fight profile
# --------------------------------------------------------------------------
# A MISSING profile value is itself a leak: ufcstats fills in reach, height and
# date of birth for fighters who stay in the UFC, so in 2005-2022 a fighter
# with no reach listed won only 9% of bouts (52% otherwise). The blank secretly
# says "this fighter is about to be cut". So we fill every gap with an ordinary-
# looking estimate built from profile facts only (never from results), and no
# model ever sees which values were missing.
TYPICAL_AGE = 30.0   # median age on fight night, training bouts 2005-2022 (29.98)


def impute_profiles(fighters: pd.DataFrame) -> pd.DataFrame:
    """Fill missing height / reach / stance with typical values from other profiles.

    height: median height of fighters listed at the same weight (else overall median)
    reach : height + the median reach-minus-height gap across all profiles (2 in)
    stance: Orthodox (the most common)
    """
    t = fighters.copy()
    missing = t.height_in.isna() | t.reach_in.isna() | t.stance.isna()
    by_weight = t.groupby("weight_lb").height_in.median()
    t["height_in"] = t.height_in.fillna(t.weight_lb.map(by_weight)).fillna(t.height_in.median()).round()
    ape = (t.reach_in - fighters.height_in).median()
    t["reach_in"] = t.reach_in.fillna(t.height_in + ape).round()
    t["stance"] = t.stance.fillna("Orthodox")
    t["profile_imputed"] = missing
    return t
def fighter_features(fights: pd.DataFrame, stats: pd.DataFrame, fighters: pd.DataFrame,
                     params: EloParams) -> pd.DataFrame:
    a = appearances(fights, stats)
    g = a.groupby("fighter_id", sort=False)
    F = a[["fight_id", "fighter_id", "opponent_id", "corner", "date", "bout_seq"]].copy()

    # experience
    F["n_fights"] = g.cumcount().astype(float)
    F["debut"] = (F.n_fights == 0).astype(float)
    F["days_since_last"] = (a.date - g.date.shift(1)).dt.days.astype(float)

    # Elo before this bout (replayed here so that deleting later fights re-computes it too)
    elo = replay(fights, params)
    elo_long = pd.concat([
        elo[["fight_id", "red_id", "red_elo_pre", "blue_elo_pre"]].set_axis(
            ["fight_id", "fighter_id", "elo", "opp_elo"], axis=1),
        elo[["fight_id", "blue_id", "blue_elo_pre", "red_elo_pre"]].set_axis(
            ["fight_id", "fighter_id", "elo", "opp_elo"], axis=1)])
    F = F.merge(elo_long, on=["fight_id", "fighter_id"], how="left")
    a["opp_elo"] = F["opp_elo"].values
    # strength of schedule: average pre-fight Elo of the opponents faced so far
    F["opp_elo_avg"] = _ratio(_prior_sums(a, ["opp_elo"])["car"]["opp_elo"], F.n_fights)
    F = F.drop(columns="opp_elo")

    # record, finishes
    rec = _prior_sums(a, RECORD_COLS)["car"]
    F["wins"], F["losses"], F["draws"] = rec.win, rec.loss, rec.draw
    F["win_rate"] = _ratio(rec.win, rec.win + rec.loss)
    F["ko_win_share"] = _ratio(rec.ko_win, rec.win)
    F["sub_win_share"] = _ratio(rec.sub_win, rec.win)
    F["finish_win_share"] = _ratio(rec.ko_win + rec.sub_win, rec.win)
    F["finished_loss_share"] = _ratio(rec.ko_loss + rec.sub_loss, rec.loss)

    # rate stats over four windows
    sums = _prior_sums(a, SUM_COLS)
    ewm, ws, ls = _prior_ewm_and_streaks(a, SUM_COLS, EWM_HALFLIFE)
    sums["ewm"] = ewm
    F["win_streak"], F["loss_streak"] = ws, ls
    for w in WINDOWS:
        s = sums[w]
        for name, (num, den, scale, one_minus) in RATES.items():
            r = scale * _ratio(s[num], s[den])
            F[f"{name}_{w}"] = 1.0 - r if one_minus else r
    F["minutes_car"] = sums["car"]["minutes"]          # how much data the career rates rest on

    # tale of the tape (fixed facts; age is worked out on the fight date)
    tape = impute_profiles(fighters).set_index("fighter_id")
    dob = F.fighter_id.map(tape.dob)
    F["age"] = ((F.date - dob).dt.days / 365.25).fillna(TYPICAL_AGE)
    F["height_in"] = F.fighter_id.map(tape.height_in)
    F["reach_in"] = F.fighter_id.map(tape.reach_in)
    F["profile_imputed"] = F.fighter_id.map(tape.profile_imputed) | dob.isna()   # audit only, never a feature
    stance = F.fighter_id.map(tape.stance)
    F["southpaw"] = (stance == "Southpaw").astype(float)
    F["switch"] = (stance == "Switch").astype(float)
    return F.sort_values(["date", "bout_seq", "fight_id", "corner"], kind="stable").reset_index(drop=True)


FEATURES = (["elo", "n_fights", "debut", "days_since_last", "opp_elo_avg", "wins", "losses", "win_rate",
             "win_streak", "loss_streak", "ko_win_share", "sub_win_share", "finish_win_share",
             "finished_loss_share", "minutes_car", "age", "height_in", "reach_in", "southpaw", "switch"]
            + [f"{r}_{w}" for w in WINDOWS for r in RATES])

_BASE_LABELS = {
    "elo": "Elo rating", "n_fights": "UFC fights", "debut": "UFC debut", "days_since_last": "Days since last fight",
    "opp_elo_avg": "Avg. opponent Elo", "wins": "UFC wins", "losses": "UFC losses", "win_rate": "UFC win rate",
    "win_streak": "Win streak", "loss_streak": "Losing streak", "ko_win_share": "Wins by KO/TKO (share)",
    "sub_win_share": "Wins by submission (share)", "finish_win_share": "Wins by finish (share)",
    "finished_loss_share": "Losses by finish (share)", "minutes_car": "UFC minutes fought", "age": "Age",
    "height_in": "Height", "reach_in": "Reach", "southpaw": "Southpaw", "switch": "Switch stance",
    "slpm": "Sig. strikes landed / min", "sapm": "Sig. strikes absorbed / min", "str_acc": "Striking accuracy",
    "str_def": "Striking defense", "td15": "Takedowns / 15 min", "td_acc": "Takedown accuracy",
    "td_def": "Takedown defense", "sub15": "Sub attempts / 15 min", "ctrl_share": "Control time share",
    "kd15": "Knockdowns / 15 min",
}
_WINDOW_LABELS = {"car": "career", "l3": "last 3", "l5": "last 5", "ewm": "recent form"}


def feature_label(name: str) -> str:
    """'d_slpm_l3' -> 'Sig. strikes landed / min (last 3)'."""
    n = name[2:] if name[:2] in ("a_", "b_", "d_") else name
    base, _, win = n.rpartition("_")
    if win in _WINDOW_LABELS and base in _BASE_LABELS:
        return f"{_BASE_LABELS[base]} ({_WINDOW_LABELS[win]})"
    return _BASE_LABELS.get(n, n)


# Groups for explaining a prediction. The model has 60 differences; the dashboard's
# walk-through adds them up into stats a fan recognises. A rate's four versions
# (career / last 3 / last 5 / recent form) always land in the same group. Grouping only
# sums contributions, so the group totals still add up exactly to the model's answer.
# Elo is built from a fighter's results, so record, streaks and experience sit in the Elo
# group: on their own, once Elo is counted, the model trims back what overlaps and their
# pushes would point against the better record - true, but confusing to read.
# (group label, feature whose value is shown for each fighter, base features in the group)
FEATURE_GROUPS = [
    ("Elo and record", "elo", ["elo", "n_fights", "wins", "losses", "minutes_car", "win_rate", "win_streak",
                               "loss_streak"]),
    ("Age", "age", ["age"]),
    ("UFC debut", "debut", ["debut"]),
    ("Strength of past opponents", "opp_elo_avg", ["opp_elo_avg"]),
    ("Time since last fight", "days_since_last", ["days_since_last"]),
    ("Size (height and reach)", "reach_in", ["height_in", "reach_in"]),
    ("Stance", "southpaw", ["southpaw", "switch"]),
    ("Striking output", "slpm_car", ["slpm"]),
    ("Striking accuracy", "str_acc_car", ["str_acc"]),
    ("Striking defense", "str_def_car", ["str_def", "sapm"]),
    ("Finishing power", "finish_win_share", ["finish_win_share", "ko_win_share", "sub_win_share", "kd15"]),
    ("Durability", "finished_loss_share", ["finished_loss_share"]),
    ("Takedowns", "td15_car", ["td15", "td_acc"]),
    ("Takedown defense", "td_def_car", ["td_def"]),
    ("Control and submissions", "ctrl_share_car", ["ctrl_share", "sub15"]),
]


def feature_group(name: str) -> str:
    """'d_slpm_l3' -> 'Striking output'."""
    n = name[2:] if name[:2] in ("a_", "b_", "d_") else name
    base = n.rpartition("_")[0] if n.rpartition("_")[2] in _WINDOW_LABELS and n not in ("minutes_car",) else n
    for label, _, members in FEATURE_GROUPS:
        if base in members or n in members:
            return label
    raise KeyError(f"feature {name!r} is in no group")


# --------------------------------------------------------------------------
# 4. The model table: every bout from both sides
# --------------------------------------------------------------------------
METHOD6 = {("a", "KO/TKO"): "a_ko", ("a", "Submission"): "a_sub", ("a", "Decision"): "a_dec",
           ("b", "Decision"): "b_dec", ("b", "Submission"): "b_sub", ("b", "KO/TKO"): "b_ko"}


def split_of(date: pd.Series) -> pd.Series:
    return pd.Series(np.select([date < VALID_START, date < TEST_START], ["train", "valid"], "test"),
                     index=date.index)


def model_table(F: pd.DataFrame, fights: pd.DataFrame) -> pd.DataFrame:
    """Two rows per bout: 'a' = the fighter whose win we predict, 'b' = the opponent.

    Row 1 has a = red, row 2 has a = blue, with the label flipped. Because every
    bout appears both ways round, the model can't learn anything from which
    corner (or which listing position) a fighter was in.
    """
    side = F.set_index(["fight_id", "corner"])[FEATURES]
    red, blue = side.xs("red", level="corner"), side.xs("blue", level="corner")
    base = fights.set_index("fight_id")[["date", "bout_seq", "division", "gender", "is_title",
                                         "rounds_scheduled", "result", "method", "red_id", "blue_id"]]
    rows = []
    for a_corner, A, B in (("red", red, blue), ("blue", blue, red)):
        b_corner = "blue" if a_corner == "red" else "red"
        A_, B_ = A.reindex(base.index), B.reindex(base.index)
        winner = np.where(base.result == a_corner, "a", np.where(base.result == b_corner, "b", None))
        cols = {"a_corner": a_corner, "a_id": base[f"{a_corner}_id"], "b_id": base[f"{b_corner}_id"]}
        for f in FEATURES:
            cols[f"a_{f}"], cols[f"b_{f}"] = A_[f], B_[f]
            cols[f"d_{f}"] = A_[f] - B_[f]
        cols["a_won"] = pd.Series(np.where(winner == "a", 1.0, np.where(winner == "b", 0.0, np.nan)), index=base.index)
        cols["method6"] = pd.Series([METHOD6.get((w, m)) for w, m in zip(winner, base.method)], index=base.index)
        rows.append(pd.concat([base, pd.DataFrame(cols, index=base.index)], axis=1))
    mt = pd.concat(rows).reset_index()
    mt["split"] = split_of(mt.date)
    mt = mt.drop(columns=["red_id", "blue_id"])
    return mt.sort_values(["date", "bout_seq", "fight_id", "a_corner"], ascending=[True, True, True, False],
                          kind="stable").reset_index(drop=True)


def fill_defaults(mt: pd.DataFrame) -> pd.DataFrame:
    """Defaults for missing history (used by the linear model; LightGBM handles gaps itself).

    If either fighter has no data for a comparison (a debut, a missing reach,
    a 1990s bout with no stats), the difference is set to 0 - "no evidence
    either way" - and the debut flags let the model learn how newcomers do on average.
    """
    out = mt.copy()
    d = [c for c in out.columns if c.startswith("d_")]
    out[d] = out[d].fillna(0.0)
    return out


def build(fights, stats, fighters, params) -> tuple[pd.DataFrame, pd.DataFrame]:
    F = fighter_features(fights, stats, fighters, params)
    return F, model_table(F, fights)


def load_inputs():
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    stats = pd.read_parquet(PROCESSED / "fight_stats.parquet")
    fighters = pd.read_parquet(PROCESSED / "fighters.parquet")
    params = EloParams(**json.loads((PROCESSED / "elo_params.json").read_text())["params"])
    return fights, stats, fighters, params


def main() -> None:
    fights, stats, fighters, params = load_inputs()
    F, mt = build(fights, stats, fighters, params)
    F.to_parquet(PROCESSED / "fighter_features.parquet", index=False)
    mt.to_parquet(PROCESSED / "model_table.parquet", index=False)
    write_report(F, mt)


# --------------------------------------------------------------------------
# Report (training period only - validation and test are not looked at here)
# --------------------------------------------------------------------------
def write_report(F: pd.DataFrame, mt: pd.DataFrame) -> None:
    one = mt[mt.a_corner == "red"]
    won = one[one.a_won.notna()]
    lines = ["# Features report (Step 3)", "", "Generated by `python -m src.features`.", "",
             "## Tables",
             f"- `fighter_features`: {len(F):,} rows (one per fighter per bout) x {len(FEATURES)} features",
             f"- `model_table`: {len(mt):,} rows = {len(one):,} bouts x 2 sides; "
             f"{mt.shape[1]} columns (a_*, b_*, d_* for each feature + labels)", "",
             "| Split | Dates | Bouts with a winner | Model rows |", "|---|---|---|---|"]
    for s, lab in [("train", f"to {VALID_START[:4]}-01-01"), ("valid", VALID_START[:4]), ("test", f"{TEST_START[:4]}+")]:
        n = int((won.split == s).sum())
        lines.append(f"| {s} | {lab} | {n:,} | {2 * n:,} |")
    tr = won[(won.split == "train") & (won.date >= TUNE_START)]
    tr_all = F[(F.date >= TUNE_START) & (F.date < VALID_START)]
    lines += ["", f"## Debuts and missing data (training bouts since {TUNE_START[:4]})",
              f"- Fighter-bouts that are a UFC debut: {tr_all.debut.mean():.1%}; "
              f"bouts where at least one fighter debuts: {((tr.a_debut == 1) | (tr.b_debut == 1)).mean():.1%}",
              "- Missing share per feature (fighter-bouts): "
              + ", ".join(f"{c} {tr_all[c].isna().mean():.0%}" for c in
                          ["days_since_last", "slpm_car", "td_acc_car", "ctrl_share_car"])
              + " (stats are missing for debuts and for bouts before stats were recorded; that is "
              "known before the fight, so it is fine to use)", "",
              "## A leak we found and closed: blank profiles",
              f"- {int(tr_all.profile_imputed.sum()):,} training fighter-bouts had a blank reach, height, "
              "date of birth or stance on the fighter's profile. Those fighters won only "
              f"{F.merge(mt[mt.a_won.notna()][['fight_id', 'a_id', 'a_won']], left_on=['fight_id', 'fighter_id'], right_on=['fight_id', 'a_id']).query('profile_imputed and date >= @TUNE_START and date < @VALID_START').a_won.mean():.0%} "
              "of their bouts: profiles get completed for fighters who stay, so a blank secretly means "
              "'about to be cut' - information from the future.",
              "- Fix: every blank is filled with an ordinary-looking estimate built from profile facts only "
              f"(height from fighters of the same listed weight, reach = height + 2 in, age {TYPICAL_AGE:g}, "
              "stance Orthodox), and no feature says which values were filled. Tested in "
              "`test_missing_profile_data_is_invisible_to_the_model`.", "",
              f"## Which edges go with winning? (training bouts {TUNE_START[:4]}-{int(VALID_START[:4]) - 1}, one feature at a time)",
              "Share of bouts won by the fighter with the higher value, among bouts where both "
              "have a value and they differ. 50% = no signal. A first look only; Step 4 measures "
              "what actually helps a model.", "",
              "| Feature | Higher value won | Bouts |", "|---|---|---|"]
    edge = []
    for f in FEATURES:
        d = tr[f"d_{f}"]
        m = d.notna() & (d != 0)
        if m.sum() >= 300:
            edge.append((f, float(((d[m] > 0) == (tr.a_won[m] == 1)).mean()), int(m.sum())))
    for f, e, n in sorted(edge, key=lambda x: -abs(x[1] - 0.5)):
        lines.append(f"| {f} | {e:.1%} | {n:,} |")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "features_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
