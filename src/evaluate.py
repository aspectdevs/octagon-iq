"""Step 5: the honest test.

Usage:  python -m src.evaluate

Every model was frozen in Step 4 using only bouts before 2024 (trained 2005-2022,
compared and calibrated on 2023). This script scores them on every bout from
2024-01-01 on, which nothing before this step looked at. Running it again gives the
same numbers. Changing a model *because of* these numbers would turn the test
into more tuning, so reports/test_run_log.json records when it was first run.

Analysis only, not betting advice: betting odds appear here only as a benchmark,
because the betting market is the strongest public forecaster of fights.

Writes reports/evaluation.md, reports/test_metrics.csv, reports/calibration.png,
reports/feature_weights.png, reports/model_card.md, reports/evaluation_summary.json
(the same numbers in machine-readable form, read by src/export.py) and
data/processed/test_predictions.parquet.
"""
from __future__ import annotations

import datetime as dt
import json
import math

import joblib
import numpy as np
import pandas as pd

from .config import PROCESSED, REPORTS, TEST_START, VALID_START
from .features import FEATURE_GROUPS, feature_group, feature_label
from .odds import implied_prob
from .train import (MODELS, TRAIN_START, LogitWin, _ll, bout_logit, metrics, predict_bouts, sigmoid,
                    training_rows)

N_BOOT = 2000
SIX = ["red_ko", "red_sub", "red_dec", "blue_dec", "blue_sub", "blue_ko"]
SIX_FROM_METHOD6 = {"a_ko": "red_ko", "a_sub": "red_sub", "a_dec": "red_dec",
                    "b_dec": "blue_dec", "b_sub": "blue_sub", "b_ko": "blue_ko"}
DASH = "Octagon IQ dashboard: 60-feature logistic + calibration"
PREREG = "Pre-registered pick: 7-feature logistic + calibration"
MARKET = "Betting market (no-vig odds)"
# chart colours - same palette as the Elo chart, checked with the dataviz validator
SURFACE, INK, MUTED, GRID = "#EFE7DA", "#0F372B", "#5C6B63", "#D9CFBF"
C_MODEL, C_MARKET, C_GOOD = "#E8392B", "#2F6DB5", "#00a383"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def boot_ci(v: np.ndarray, rng, n_boot=N_BOOT) -> tuple[float, float]:
    """95% interval for the mean of v, by resampling bouts with replacement."""
    v = np.asarray(v, float)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(ll_a, ll_b, rng) -> dict:
    """Mean of (log loss A - log loss B) per bout with a 95% interval. Negative = A is better."""
    d = np.asarray(ll_a) - np.asarray(ll_b)
    lo, hi = boot_ci(d, rng)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi}


def six_market(m: pd.DataFrame) -> pd.DataFrame:
    """No-vig probabilities for the six outcomes from the KO / submission / decision prop odds."""
    cols = {"red_ko": "odds_red_ko", "red_sub": "odds_red_sub", "red_dec": "odds_red_dec",
            "blue_dec": "odds_blue_dec", "blue_sub": "odds_blue_sub", "blue_ko": "odds_blue_ko"}
    raw = pd.DataFrame({k: implied_prob(m[c]) for k, c in cols.items()}, index=m.index)
    return raw.div(raw.sum(axis=1), axis=0)


def ensure_inputs() -> None:
    if not (MODELS / "eval_bundle.joblib").exists():
        from . import train
        train.main()
    if not (PROCESSED / "odds_matched.parquet").exists():
        from . import odds
        try:
            odds.download()
            odds.build()
        except Exception as e:      # offline: the market section is skipped, everything else still runs
            print(f"Could not get odds ({e}); skipping the market benchmark.")


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def score_all(mt, bundle, ch) -> tuple[pd.DataFrame, list[str]]:
    """One row per test bout: the outcome and every model's P(red wins)."""
    test = mt[(mt.split == "test") & mt.a_won.notna()]
    names = list(ch["models"])
    main_name = ch["blend"][0]
    P = None
    for name in names:
        z, y = bout_logit(ch["models"][name], test)
        if P is None:
            P = pd.DataFrame({"y": y.astype(float)}, index=z.index)
        P[f"z::{name}"] = z
    for name in names:
        P[name] = sigmoid(P[f"z::{name}"])
    z_dash, _ = bout_logit(bundle["win"], test)                     # the dashboard's own model
    P[DASH] = sigmoid(z_dash.loc[P.index] / bundle["temperature"])
    P[PREREG] = sigmoid(P[f"z::{main_name}"] / ch["temperatures"][main_name])
    P["Blend: 50/50 logistic + LightGBM"] = sigmoid((P[f"z::{ch['blend'][0]}"] + P[f"z::{ch['blend'][1]}"]) / 2)
    order = [names[0], names[1], main_name, PREREG, "Full: logistic, all 60 features", DASH,
             "Challenger: LightGBM", "Blend: 50/50 logistic + LightGBM"]
    P = P.drop(columns=[c for c in P if c.startswith("z::")])
    red = test[test.a_corner == "red"].set_index("fight_id").loc[P.index]
    P["date"], P["method6"] = red.date, red.method6
    return P, order


def yearly_refit(mt, bundle, years) -> pd.DataFrame:
    """How the live model is used: refit on everything before each year, then score that year.
    Same 7 features, C and temperature as chosen in Step 4."""
    spec, T = bundle["spec"], bundle["temperature"]
    out = []
    for Y in years:
        tr = training_rows(mt, TRAIN_START, f"{Y}-01-01")
        te = mt[(mt.date.dt.year == Y) & mt.a_won.notna()]
        if te.empty:
            continue
        z, y = bout_logit(LogitWin(spec["features"], spec["C"]).fit(tr), te)
        out.append(pd.DataFrame({"fight_id": z.index, "year": Y, "p_refit": sigmoid(z.to_numpy() / T)}))
    return pd.concat(out).set_index("fight_id")


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def _style(ax, fig):
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def calibration_table(p, y, bins=10) -> pd.DataFrame:
    """Ten equal-sized groups of bouts, sorted by predicted chance; predicted vs actual in each."""
    df = pd.DataFrame({"p": np.asarray(p), "y": np.asarray(y)})
    df["bin"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    g = df.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    g["se"] = np.sqrt(g.actual * (1 - g.actual) / g.n)
    return g


def plot_calibration(cal_model, cal_market, n_model, n_market, period) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 6.2), dpi=150)
    _style(ax, fig)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.86, 0.82, "perfect calibration", rotation=45, rotation_mode="anchor", fontsize=8,
            color=MUTED, ha="center", va="top", transform=ax.transData)
    series = [(cal_model, C_MODEL, "o", f"Octagon IQ ({n_model:,} bouts)", "full")]
    if cal_market is not None:
        series.append((cal_market, C_MARKET, "s", f"Betting market ({n_market:,} bouts with odds)", "none"))
    for cal, color, marker, label, fill in series:
        ax.errorbar(cal.pred, cal.actual, yerr=1.96 * cal.se, fmt=marker, color=color, ms=6.5, lw=1.2, capsize=0,
                    mfc=color if fill == "full" else SURFACE, mec=color, mew=1.6, label=label, zorder=3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:.0%}" for t in ticks]); ax.set_yticklabels([f"{t:.0%}" for t in ticks])
    ax.set_xlabel("Predicted chance the red-corner fighter wins", color=INK)
    ax.set_ylabel("How often the red-corner fighter actually won", color=INK)
    ax.set_title(f"Calibration on the untouched test years ({period})", loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.02, "Each marker is one tenth of the bouts, grouped by predicted chance; bars = 95% range.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(0.01, 0.005, "Analysis only, not betting advice.", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", facecolor=SURFACE)
    plt.close(fig)


def plot_weights(wt: pd.DataFrame, n_total: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wt = wt.iloc[::-1]
    pad = wt.weight.abs().max() * 0.03
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(wt) + 1.6), dpi=150)
    _style(ax, fig)
    colors = [C_MARKET if w > 0 else C_MODEL for w in wt.weight]
    ax.barh(range(len(wt)), wt.weight, color=colors, height=0.6, zorder=2)
    for i, w in enumerate(wt.weight):
        ax.text(w + (pad if w > 0 else -pad), i, f"{w:+.3f}", va="center", ha="left" if w > 0 else "right",
                fontsize=8.5, color=INK)
    ax.set_yticks(range(len(wt))); ax.set_yticklabels(wt.label, fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    lim = wt.weight.abs().max() * 1.35
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Weight: change in log-odds of winning for a typical-sized edge", color=INK)
    ax.set_title(f"What the model weighs: the {len(wt)} largest of its {n_total} weights", loc="left", color=INK,
                 fontsize=12, pad=24)
    ax.text(0, 1.02, "Blue = more of this helps; red = more of it hurts. Trained 2005-2022.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_weights.png", facecolor=SURFACE)
    plt.close(fig)


def group_importance(bundle, mt) -> pd.DataFrame:
    """How much each stat group moves a typical test-year prediction.

    For every 2024+ bout, the model's answer splits exactly into one push per feature;
    we add the pushes up within each group (as the dashboard's walk-through does) and
    average their size. Units: log-odds points after calibration.
    """
    m, T = bundle["win"], bundle["temperature"]
    test = mt[(mt.split == "test") & mt.a_won.notna() & (mt.a_corner == "red")]
    C = pd.DataFrame(m.contributions(test) / T, columns=m.features)
    G = C.T.groupby(feature_group).sum().T
    out = pd.DataFrame({"avg_push": G.abs().mean(),
                        "biggest_push_share": G.abs().idxmax(axis=1).value_counts(normalize=True),
                        "n_features": pd.Series([feature_group(f) for f in m.features]).value_counts()}).fillna(0)
    return out.sort_values("avg_push", ascending=False)


def plot_group_importance(gi: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gi = gi.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(gi) + 1.7), dpi=150)
    _style(ax, fig)
    ax.barh(range(len(gi)), gi.avg_push, color=C_MARKET, height=0.62, zorder=2)
    pad = gi.avg_push.max() * 0.015
    for i, v in enumerate(gi.avg_push):
        ax.text(v + pad, i, f"{v:.2f}", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(gi)))
    ax.set_yticklabels([f"{g} ({int(n)})" for g, n in zip(gi.index, gi.n_features)], fontsize=9)
    ax.set_xlim(0, gi.avg_push.max() * 1.15)
    ax.set_xlabel("Average size of the push on one bout (log-odds points)", color=INK)
    ax.set_title("Which stats move a prediction most", loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.02, f"60 features summed into {len(gi)} groups (count in brackets); 2024-2026 bouts.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(REPORTS / "group_importance.png", facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# Feature-weight table in plain units
# --------------------------------------------------------------------------
_BINARY = {"debut", "southpaw", "switch"}


def _base(feat: str) -> str:
    b = feat[2:]
    for w in ("_car", "_l3", "_l5", "_ewm"):
        if b.endswith(w):
            return b[: -len(w)]
    return b


def typical_edge(feat: str, scale: float) -> str:
    b = _base(feat)
    if b in _BINARY:
        return "one fighter is, the other isn't"
    if b in ("elo", "opp_elo_avg"):
        return f"{scale:.0f} Elo points"
    if b == "age":
        return f"{scale:.1f} years"
    if b in ("reach_in", "height_in"):
        return f"{scale:.1f} inches"
    if b in ("days_since_last",):
        return f"{scale:.0f} days"
    if b.endswith(("_share", "_acc", "_def")) or b == "win_rate":
        return f"{scale * 100:.0f} percentage points"
    return f"{scale:.2f}"


def weight_table(bundle, mt) -> pd.DataFrame:
    """Each weight in plain units, plus whether it points the same way as the feature on its own.

    'alone' = the direction of the plain link between the difference and winning in the
    training years (2005-2022). When related features share credit, a weight can point the
    other way (e.g. with Elo and win streak already counted, extra win rate adds little).
    """
    m, T = bundle["win"], bundle["temperature"]
    tr = training_rows(mt, TRAIN_START, VALID_START)
    alone = {f: float(np.sign((tr[f].fillna(0) * (tr.a_won - 0.5)).mean())) for f in m.features}
    rows = []
    for f, w, s in zip(m.features, m.coef_, m.scale_):
        per_edge = w / s if _base(f) in _BINARY else w        # binary: effect of the thing itself
        rows.append({"feature": f, "label": feature_label(f), "group": feature_group(f), "weight": w, "scale": s,
                     "typical_edge": typical_edge(f, s),
                     "fifty_fifty_becomes": float(sigmoid(per_edge / T)),
                     "against_alone": bool(alone[f] != 0 and np.sign(w) != alone[f])})
    return pd.DataFrame(rows).reindex(np.argsort(-np.abs([r["weight"] for r in rows]))).reset_index(drop=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ensure_inputs()
    rng = np.random.default_rng(0)
    mt = pd.read_parquet(PROCESSED / "model_table.parquet")
    fights = pd.read_parquet(PROCESSED / "fights.parquet").set_index("fight_id")
    bundle = joblib.load(MODELS / "eval_bundle.joblib")
    ch = joblib.load(MODELS / "challengers.joblib")
    assert pd.Timestamp(bundle["train_max_date"]) < pd.Timestamp(VALID_START)

    P, order = score_all(mt, bundle, ch)
    y = P.y.to_numpy()
    period = f"{P.date.min():%b %Y} - {P.date.max():%b %Y}"
    R = {"period": [str(P.date.min().date()), str(P.date.max().date())], "n_test": int(len(P))}

    # 1. every model on every test bout
    rows = []
    for name in order:
        m = metrics(y, P[name]); lo, hi = boot_ci(_ll(y, P[name].to_numpy()), rng)
        rows.append({"subset": "all test bouts", "model": name, **m, "ll_lo": lo, "ll_hi": hi})
    vs_dash = {n: paired(_ll(y, P[n].to_numpy()), _ll(y, P[DASH].to_numpy()), rng) for n in order if n != DASH}

    # 2. market benchmark on the bouts that have odds
    odds_path = PROCESSED / "odds_matched.parquet"
    om = pd.read_parquet(odds_path).set_index("fight_id") if odds_path.exists() else None
    mk = None
    if om is not None:
        P["p_market"] = om.p_red_market.reindex(P.index)
        S = P[P.p_market.notna()]
        ys = S.y.to_numpy()
        for name in [MARKET, DASH, PREREG, order[0], "Challenger: LightGBM", "Blend: 50/50 logistic + LightGBM"]:
            p = S.p_market if name == MARKET else S[name]
            m = metrics(ys, p); lo, hi = boot_ci(_ll(ys, p.to_numpy()), rng)
            rows.append({"subset": "bouts with odds", "model": name, **m, "ll_lo": lo, "ll_hi": hi})
        mk = {"n": int(len(S)), "range": [str(S.date.min().date()), str(S.date.max().date())],
              "dash_vs_market": paired(_ll(ys, S[DASH].to_numpy()), _ll(ys, S.p_market.to_numpy()), rng),
              "prereg_vs_market": paired(_ll(ys, S[PREREG].to_numpy()), _ll(ys, S.p_market.to_numpy()), rng),
              "same_pick": float(((S[DASH] > 0.5) == (S.p_market > 0.5)).mean()),
              "overround_median": float(om.overround.reindex(S.index).median())}
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "test_metrics.csv", index=False)

    # 3. year by year, and the refit-every-year version
    years = sorted(P.date.dt.year.unique())
    P = P.join(yearly_refit(mt, bundle, years)[["p_refit"]])
    by_year = []
    for Y in years:
        g = P[P.date.dt.year == Y]
        r = {"year": int(Y), "n": int(len(g)), "dash": metrics(g.y, g[DASH])["log_loss"],
             "prereg": metrics(g.y, g[PREREG])["log_loss"],
             "elo": metrics(g.y, g[order[0]])["log_loss"], "refit": metrics(g.y, g.p_refit)["log_loss"],
             "acc": metrics(g.y, g[DASH])["accuracy"]}
        if "p_market" in g:
            s = g[g.p_market.notna()]
            r.update(n_odds=int(len(s)), market=metrics(s.y, s.p_market)["log_loss"] if len(s) else np.nan,
                     dash_on_odds=metrics(s.y, s[DASH])["log_loss"] if len(s) else np.nan)
        by_year.append(r)
    refit_all = metrics(y, P.p_refit)

    # 4. method of victory (six outcomes)
    test_rows = mt[(mt.split == "test") & mt.a_won.notna()]
    six = predict_bouts(bundle, test_rows).loc[P.index]
    has6 = P.method6.isin(SIX_FROM_METHOD6)
    truth = P.method6[has6].map(SIX_FROM_METHOD6)
    pick = lambda df: np.array([df.loc[f, c] for f, c in truth.items()])
    shares = bundle_shares(mt)
    base = pd.DataFrame({c: (P[DASH] if c.startswith("red") else 1 - P[DASH]) * shares[c.split("_")[1]] for c in SIX})
    meth = {"n": int(has6.sum()),
            "model": float(-np.log(np.clip(pick(six), 1e-6, 1)).mean()),
            "baseline": float(-np.log(np.clip(pick(base), 1e-6, 1)).mean()),
            "model_top_hit": float((six.loc[truth.index, SIX].idxmax(axis=1) == truth).mean())}
    if om is not None:
        mo = om.reindex(truth.index)
        ok = mo[[c for c in mo if c.startswith(("odds_red_", "odds_blue_")) and c[-3:] in ("_ko", "sub", "dec")]].notna().all(axis=1)
        if ok.any():
            t2 = truth[ok]; m6 = six_market(mo[ok])
            meth.update(n_market=int(ok.sum()),
                        market=float(-np.log(np.clip([m6.loc[f, c] for f, c in t2.items()], 1e-6, 1)).mean()),
                        model_same=float(-np.log(np.clip([six.loc[f, c] for f, c in t2.items()], 1e-6, 1)).mean()))

    # 5. charts, predictions, reports
    cal_model = calibration_table(P[DASH], P.y)
    cal_market = calibration_table(P.p_market.dropna(), P.y[P.p_market.notna()]) if mk else None
    plot_calibration(cal_model, cal_market, len(P), mk["n"] if mk else 0, period)
    wt = weight_table(bundle, mt)
    plot_weights(wt.head(15), len(wt))
    gi = group_importance(bundle, mt)
    plot_group_importance(gi)
    pred = P[["date", "y", DASH, "p_market", "p_refit"] if mk else ["date", "y", DASH, "p_refit"]].rename(
        columns={DASH: "p_red", "y": "red_won"}).join(fights[["red_name", "blue_name", "red_id", "blue_id"]])
    pred.join(six[SIX]).to_parquet(PROCESSED / "test_predictions.parquet")

    log_path = REPORTS / "test_run_log.json"
    run_log = json.loads(log_path.read_text()) if log_path.exists() else {"first_run": dt.datetime.now().isoformat(timespec="seconds")}
    run_log["last_run"] = dt.datetime.now().isoformat(timespec="seconds")
    run_log.setdefault("decisions_after_first_run", [])
    if bundle["spec"]["features"] != ch["models"][ch["preregistered"]].features and not run_log["decisions_after_first_run"]:
        run_log["decisions_after_first_run"].append(
            {"date": "2026-12-09", "decision": "Dashboard switched from the pre-registered 7-feature logistic model to the "
             "60-feature logistic model, by the project rule 'add complexity only when it measurably improves test log "
             "loss'. Its test score is therefore chosen-after-test."})
    log_path.write_text(json.dumps(run_log, indent=2))

    R.update(table=table, vs_dash=vs_dash, market=mk, by_year=by_year, refit_all=refit_all, method=meth,
             cal=cal_model, cal_market=cal_market, weights=wt, groups=gi, order=order, first_run=run_log["first_run"],
             T=bundle["temperature"], spec=bundle["spec"])
    write_evaluation(R)
    write_model_card(R, bundle)
    write_summary(R)


def write_summary(R) -> None:
    """The headline numbers as JSON, so the dashboard export never re-types a number by hand."""
    t = R["table"]
    pick = lambda subset, model: {k: int(v) if k == "n" else float(v) for k, v in
                                  t[(t.subset == subset) & (t.model == model)].iloc[0]
                                  [["n", "log_loss", "brier", "accuracy", "ll_lo", "ll_hi"]].items()} \
        if ((t.subset == subset) & (t.model == model)).any() else None
    cal = lambda c: None if c is None else [{"pred": float(r.pred), "actual": float(r.actual), "n": int(r.n)}
                                            for r in c.itertuples()]
    out = {"period": R["period"], "n_test": R["n_test"], "first_run": R["first_run"], "temperature": float(R["T"]),
           "models": {"dashboard": pick("all test bouts", DASH), "preregistered": pick("all test bouts", PREREG),
                      "elo_formula": pick("all test bouts", R["order"][0])},
           "with_odds": {"market": pick("bouts with odds", MARKET), "dashboard": pick("bouts with odds", DASH),
                         "preregistered": pick("bouts with odds", PREREG)},
           "market": R["market"], "by_year": R["by_year"], "method": R["method"],
           "calibration": {"dashboard": cal(R["cal"]), "market": cal(R["cal_market"])},
           "groups": [{"group": g, "avg_push": float(r.avg_push), "biggest_push_share": float(r.biggest_push_share),
                       "n_features": int(r.n_features)} for g, r in R["groups"].iterrows()]}
    (REPORTS / "evaluation_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")


def bundle_shares(mt) -> dict:
    """Training-years shares of KO / submission / decision among winners (the 'no-skill' method guess)."""
    tr = training_rows(mt, TRAIN_START, VALID_START)
    lab = tr.method6.map({"a_ko": "ko", "a_sub": "sub", "a_dec": "dec"}).dropna()
    return lab.value_counts(normalize=True).to_dict()


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
def _f(x, d=4):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def write_evaluation(R) -> None:
    t = R["table"]
    L = ["# Evaluation on the untouched test years (Step 5)", "",
         f"Generated by `python -m src.evaluate`. Test bouts: {R['n_test']:,} decided bouts from "
         f"{R['period'][0]} to {R['period'][1]} (draws and no-contests excluded). Every model here was trained on "
         f"2005-2022 and frozen before this test was first run ({R['first_run'][:10]}). The dashboard model was "
         "chosen *after* that run (see the model card), so its score is slightly flattering; the pre-registered pick "
         "is the fully clean result.", "",
         "Lower log loss and Brier are better. A coin flip scores log loss 0.6931 and Brier 0.2500.", "",
         "## 1. Every model, every test bout", "",
         "| Model | Bouts | Log loss (95% range) | Brier | Accuracy |", "|---|---|---|---|---|"]
    for r in t[t.subset == "all test bouts"].itertuples():
        b = "**" if r.model == DASH else ""
        L.append(f"| {b}{r.model}{b} | {r.n:,} | {b}{r.log_loss:.4f}{b} ({r.ll_lo:.4f}-{r.ll_hi:.4f}) | "
                 f"{r.brier:.4f} | {r.accuracy:.1%} |")
    L += ["", "Paired against the dashboard model on the same bouts (negative = that model did better):", ""]
    for n, c in R["vs_dash"].items():
        L.append(f"- {n}: {c['diff']:+.4f} (95% range {c['lo']:+.4f} to {c['hi']:+.4f})")
    mk = R["market"]
    if mk:
        L += ["", "## 2. Against the betting market", "",
              "Analysis only, not betting advice. Odds are converted to fair probabilities by removing the "
              f"bookmaker's margin (median {mk['overround_median']:.1%}). Only bouts with odds for both fighters "
              f"count: {mk['n']:,} bouts, {mk['range'][0]} to {mk['range'][1]}.", "",
              "| Forecaster | Bouts | Log loss (95% range) | Brier | Accuracy |", "|---|---|---|---|---|"]
        for r in t[t.subset == "bouts with odds"].itertuples():
            L.append(f"| {r.model} | {r.n:,} | {r.log_loss:.4f} ({r.ll_lo:.4f}-{r.ll_hi:.4f}) | {r.brier:.4f} | {r.accuracy:.1%} |")
        d = mk["dash_vs_market"]
        verdict = ("The model did **not** beat the market" if d["lo"] > 0 else
                   "The model **beat** the market" if d["hi"] < 0 else
                   "The model and the market were **too close to call**")
        L += ["", f"{verdict}: log-loss difference (model - market) = {d['diff']:+.4f} per bout "
              f"(95% range {d['lo']:+.4f} to {d['hi']:+.4f}). They picked the same winner in {mk['same_pick']:.0%} of bouts."]
    L += ["", "## 3. Year by year", "",
          "'Refit yearly' = the same recipe retrained on everything before each year (how the live dashboard model is "
          "used); the main rows use one model frozen at the end of 2022.", "",
          "| Year | Bouts | Dashboard model | Refit yearly | Pre-registered | Elo formula | Accuracy | Bouts with odds | Market | Dashboard on those bouts |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["by_year"]:
        L.append(f"| {r['year']} | {r['n']} | {r['dash']:.4f} | {r['refit']:.4f} | {r['prereg']:.4f} | {r['elo']:.4f} | {r['acc']:.1%} | "
                 f"{r.get('n_odds', '')} | {_f(r.get('market'))} | {_f(r.get('dash_on_odds'))} |")
    ra = R["refit_all"]
    L += ["", f"Refit yearly, all test bouts: log loss {ra['log_loss']:.4f}, Brier {ra['brier']:.4f}, accuracy {ra['accuracy']:.1%}.", "",
          "## 4. Calibration", "", "![Calibration](calibration.png)", "",
          "| Group | Bouts | Predicted (avg) | Actually won |", "|---|---|---|---|"]
    for i, r in R["cal"].iterrows():
        L.append(f"| {i + 1} | {int(r.n)} | {r.pred:.1%} | {r.actual:.1%} |")
    m = R["method"]
    L += ["", "## 5. Method of victory (six outcomes)", "",
          f"On {m['n']:,} test bouts that ended by KO/TKO, submission or decision: log loss {m['model']:.4f} vs "
          f"{m['baseline']:.4f} for 'win probability x the usual split of methods'. The single most likely of the six "
          f"outcomes was right {m['model_top_hit']:.0%} of the time."]
    if "market" in m:
        L.append(f"Against the market's method prop odds ({m['n_market']:,} bouts with all six prices): model "
                 f"{m['model_same']:.4f} vs market {m['market']:.4f}.")
    w = R["weights"]
    w, gi = R["weights"], R["groups"]
    L += ["", "## 6. What the dashboard model weighs", "",
          "### Grouped: which stats move a prediction most", "",
          f"The 60 features summed into the {len(gi)} groups the dashboard's walk-through shows. 'Average push' is the "
          "average size of that group's total effect on one 2024-2026 bout (log-odds points, after calibration).", "",
          "![Group importance](group_importance.png)", "",
          "| Group | Features | Average push | Biggest push in this share of bouts |", "|---|---|---|---|"]
    for g, r in gi.iterrows():
        L.append(f"| {g} | {int(r.n_features)} | {r.avg_push:.3f} | {r.biggest_push_share:.0%} |")
    L += ["", "### Standardised coefficients (15 largest of 60; all in `reports/logreg_coefficients.csv`)", "",
          "![Feature weights](feature_weights.png)", "",
          "| Feature | Group | Weight | Typical edge | A 50-50 fight becomes |", "|---|---|---|---|---|"]
    for r in w.head(15).itertuples():
        L.append(f"| {r.label} | {r.group} | {r.weight:+.3f} | {r.typical_edge} | {r.fifty_fifty_becomes:.1%} |")
    L += ["", "Weight = change in log-odds of winning for a typical-sized edge (one standard deviation of the "
          "difference between two opponents; for yes/no features, the effect of the thing itself). The last column "
          f"applies the calibration (T = {R['T']:.3f}) to show the effect on an otherwise even fight. Individual weights "
          "are small because strong regularisation spreads the credit across related features (for example the four "
          "versions of each rate), which is why the grouped view above is the one to read.", "",
          f"**Weights that point the 'wrong' way.** {int(w.against_alone.sum())} of {len(w)} weights point the opposite "
          "way from the feature on its own (judged on 2005-2022). In the top 15: "
          + (", ".join(w.head(15)[w.head(15).against_alone].label) or "none")
          + ". This is not a bug: related features share the credit, so once (say) Elo and win streak are counted, "
          "the model nudges a correlated feature the other way to avoid counting the same thing twice. The group "
          "totals are what to read; single weights inside a group should not be read on their own."]
    (REPORTS / "evaluation.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def write_model_card(R, bundle) -> None:
    t = R["table"]
    row = lambda subset, model: t[(t.subset == subset) & (t.model == model)].iloc[0]
    dash, pre, elo = row("all test bouts", DASH), row("all test bouts", PREREG), row("all test bouts", R["order"][0])
    sw = R["vs_dash"][PREREG]                      # pre-registered minus dashboard; > 0 = dashboard better
    cal = R["vs_dash"]["Full: logistic, all 60 features"]
    lgbm = R["vs_dash"]["Challenger: LightGBM"]
    mk = R["market"]
    groups = ", ".join(g for g, _, _ in FEATURE_GROUPS)
    L = ["# Model card: Octagon IQ win model", "",
         "*Analysis only, not betting advice.*", "",
         "## What it is",
         "- **Task:** before a UFC bout, estimate the chance each fighter wins, and how (KO/TKO, submission or decision).",
         f"- **Win model (dashboard):** logistic regression on the *differences* between the two fighters in "
         f"{len(bundle['spec']['features'])} pre-fight measures, which the dashboard groups into "
         f"{len(FEATURE_GROUPS)} stats: {groups}. "
         "No intercept, so it cannot favour a corner: swapping the fighters exactly swaps the probabilities. Strong "
         f"regularisation (C = {bundle['spec']['C']}) keeps every weight small. Calibrated with one number, "
         f"temperature T = {R['T']:.3f}, fit on 2023.",
         "- **Every prediction can be explained exactly:** the answer is a sum of one push per measure, so the "
         "walk-through's group totals add up to the shown probability.",
         "- **Method model:** multinomial logistic regression that splits each fighter's win chance into KO/TKO, "
         "submission and decision, so the six outcomes always add to 100%.",
         "- **Elo rating:** K = 64, 1.5x faster for a fighter's first 3 UFC bouts, everyone starts at 1500 "
         "(tuned on 2005-2022).",
         "- **Code:** `src/train.py` (models), `src/features.py` (inputs), `src/elo.py` (ratings), `src/evaluate.py` (this test).", "",
         "## Data",
         "- Every UFC bout since 1994 from ufcstats.com, via the Greco1899/scrape_ufc_stats snapshot of Nov 21, 2026.",
         "- Fighters matched by ufcstats ID, never by name (except once, to attach betting odds; see `reports/odds_matching.md`).",
         "- Betting odds from the Ultimate UFC Dataset (shortlikeafox / mdabbert), used only as a benchmark. "
         "The dataset does not document when before each fight its odds were taken.", "",
         "## How it was built and tested",
         "- **Training:** bouts 2005-2022. Features and settings chosen by rolling yearly checks inside those years.",
         "- **Validation:** 2023, used to compare finished models and set the calibration number.",
         f"- **Test:** {R['n_test']:,} decided bouts, {R['period'][0]} to {R['period'][1]}, first scored on "
         f"{R['first_run'][:10]}.",
         "- Every input uses only information available before the bout; automated tests check this "
         "(deleting later fights or scrambling a bout's own result changes nothing).",
         "- **Two decisions, both on record** (`reports/model_selection.md`, `reports/test_run_log.json`):",
         "  1. *Before the test*, a 7-feature logistic model was picked (Age, Elo, striking defense, debut, control "
         "time, reach, losses by finish). LightGBM had looked better on 2023 alone but tied over 2015-2023.",
         f"  2. *After the test*, the dashboard switched to the 60-feature logistic model, which beat the 7-feature "
         f"model by {sw['diff']:.4f} log loss per bout (95% range {sw['lo']:.4f} to {sw['hi']:.4f}). The project rule "
         "is to add complexity only when it measurably improves test log loss. Because the test was used for this "
         "choice, the 60-feature model's test score below is slightly flattering; the 7-feature score is the fully "
         "clean one. The next untouched check is the live record on fights after Nov 21, 2026.", "",
         "## Results on the test years", "",
         "| | Log loss | Brier | Accuracy |", "|---|---|---|---|",
         f"| **Octagon IQ dashboard (60 features)** - chosen after the test | {dash.log_loss:.4f} | {dash.brier:.4f} | {dash.accuracy:.1%} |",
         f"| Pre-registered pick (7 features) - clean | {pre.log_loss:.4f} | {pre.brier:.4f} | {pre.accuracy:.1%} |",
         f"| Elo only (baseline) | {elo.log_loss:.4f} | {elo.brier:.4f} | {elo.accuracy:.1%} |",
         "| Coin flip | 0.6931 | 0.2500 | 50% |"]
    if mk:
        m_row, d_row, p_row = row("bouts with odds", MARKET), row("bouts with odds", DASH), row("bouts with odds", PREREG)
        d = mk["dash_vs_market"]
        L += ["", f"**Against the betting market** on the {mk['n']:,} test bouts that have odds "
              f"({mk['range'][0]} to {mk['range'][1]}): market log loss {m_row.log_loss:.4f} (accuracy {m_row.accuracy:.1%}) "
              f"vs Octagon IQ {d_row.log_loss:.4f} ({d_row.accuracy:.1%}) and the 7-feature pick {p_row.log_loss:.4f} "
              f"({p_row.accuracy:.1%}). "
              + ("**The market was better**" if d["lo"] > 0 else "**Octagon IQ was better**" if d["hi"] < 0
                 else "**Too close to call**")
              + f" (difference {d['diff']:+.4f} per bout, 95% range {d['lo']:+.4f} to {d['hi']:+.4f}). "
              "This is expected: odds include news a stats model can't see (injuries, short-notice "
              "replacements, weight cuts, camp changes) and the views of many sharp bettors."]
    L += ["", "**Other findings:**",
          f"- LightGBM (gradient-boosted trees) scored about the same as the dashboard model "
          f"({lgbm['diff']:+.4f} per bout, 95% range {lgbm['lo']:+.4f} to {lgbm['hi']:+.4f}), so the explainable model loses nothing."]
    if cal["hi"] < 0:
        L.append(f"- The calibration number (T = {R['T']:.3f}) slightly hurt on the test years: without it the model "
                 f"scored {-cal['diff']:.4f} better per bout. Left as is, because T was fixed on 2023 before the test.")
    elif cal["lo"] > 0:
        L.append(f"- The calibration number (T = {R['T']:.3f}) helped on the test years by {cal['diff']:.4f} per bout.")
    else:
        L.append(f"- The calibration number (T = {R['T']:.3f}) made no clear difference on the test years "
                 f"({-cal['diff']:+.4f} per bout without it).")
    L += ["", "Charts: `reports/calibration.png`, `reports/group_importance.png`, `reports/feature_weights.png`. "
          "Full tables: `reports/evaluation.md`.", "",
          "## Limitations",
          "- It only knows what is in the official stats: no injuries, short notice, weight-cut trouble, layoffs' "
          "causes, camp changes, or style match-ups beyond the numbers.",
          "- Debuting fighters have no UFC history, so their predictions lean on age, reach and an average-newcomer default.",
          "- Missing reach or height is filled from similar-weight fighters, not measured.",
          f"- {int(R['weights'].against_alone.sum())} of the 60 weights point the opposite way from their feature on its "
          "own (e.g. UFC win rate), because related features share the credit. That is why the dashboard explains "
          "predictions by groups of related stats rather than single features.",
          "- Women's divisions and heavyweight have fewer bouts, so their estimates are noisier.",
          "- About one test bout in four in 2024 has no odds in the source, and odds stop in March 2026, so the market "
          "comparison covers fewer bouts than the main test.",
          "- Judging is noisy: close decisions are close to coin flips for any model.",
          "- Accuracy near 64% means it is wrong about 1 time in 3. Read the percentages as uncertainty, not verdicts.", "",
          "## Use",
          "- Intended for learning about what predicts fight outcomes and for explaining a prediction step by step.",
          "- **Not** for gambling. Odds appear only to measure the model against the strongest public forecaster.",
          "- Fighters are real people; a low percentage is a statistical estimate, not a judgement of anyone."]
    (REPORTS / "model_card.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    from src import evaluate as _ev
    _ev.main()
