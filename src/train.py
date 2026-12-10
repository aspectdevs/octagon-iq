"""Step 4: train and calibrate the models.

Usage:  python -m src.train      (runs the earlier steps first if their outputs are missing)

The time line, and what each part is used for:
    2005-2022  training years. Features, settings and K were all chosen here, using
               rolling yearly checks: for each year 2015..2022, train on everything
               before it and score that year.
    2023       validation year. Used only to compare the finished models and to set
               one calibration number (the temperature T).
    2024+      test years. Not used here at all; Step 5 (evaluate.py) scores them once.

Models:
    baseline A  Elo's own formula (= always pick the higher Elo)
    baseline B  logistic regression on the Elo difference only
    main        logistic regression on a short list of differences, picked one at a
                time by the rolling checks (easy to explain: one weight per feature)
    full        logistic regression on all 60 differences (for comparison)
    challenger  LightGBM (gradient-boosted trees) on the differences + a few raw values
Which model powers the dashboard, in two steps (both recorded in reports/model_selection.md):
1) Pre-registered, 2026-12-09, before any 2024+ data was scored: the main logistic model.
   My first rule - "replace it if a rival wins 2023 by more than
one bootstrap standard error" - picked LightGBM, but year-by-year checks showed
2023 was LightGBM's luckiest of nine years (2015-2023): over all nine the two are
tied, and a 50/50 blend is only ~0.003 better (it beats logistic in 7 of 9 years,
and beats both in 5 of 9). The bootstrap only measured noise
within 2023, not luck between years. We chose the model whose every number can be
explained; LightGBM and the blend are kept as challengers and scored in Step 5.
2) Changed 2026-12-09, after the Step 5 test: the full 60-feature logistic model. On
   2024-2026 it beat the main model by 0.0090 log loss per bout (95% range 0.0038-0.0142;
   both with their own 2023 calibration),
   and the project rule is "add complexity only when it measurably improves test log
   loss". It was a pre-specified candidate, not a new model, but choosing it used the
   test, so its test score is slightly flattering; the pre-registered model's score stays
   the clean headline. It is still a logistic regression, so every prediction still
   splits exactly into per-feature contributions (grouped into 15 stats for display).

Then a second, method-of-victory model: given that a fighter wins, how likely
is KO/TKO vs submission vs decision? Combined with the win probability this
gives six outcomes that add up to 100%.

Writes models/eval_bundle.joblib (trained to 2022, for the honest test in Step 5),
models/prod_bundle.joblib (same recipe refit on every bout to date, for live
predictions), models/model_info.json, reports/model_selection.md and
reports/logreg_coefficients.csv.
"""
from __future__ import annotations

import json
import math

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import PROCESSED, REPORTS, ROOT, TEST_START, VALID_START, WEIGHT_LIMITS
from .features import FEATURES, feature_group, feature_label

MODELS = ROOT / "models"
CHOSEN_KIND = "logreg_full"   # the dashboard's win model (both decisions recorded in the docstring above)
TRAIN_START = "2005-01-01"
TRAIN_START_OPTIONS = ["2001-01-01", "2005-01-01", "2010-01-01"]
CV_YEARS = list(range(2015, 2023))            # rolling checks: score each of these years
DIFF = [f"d_{f}" for f in FEATURES]
GBM_FEATURES = DIFF + ["a_elo", "b_elo", "a_n_fights", "b_n_fights", "a_age", "b_age", "rounds_scheduled"]
SELECT_MIN_GAIN = 0.0005     # stop adding features when the rolling log loss improves by less than this
SELECT_MAX = 15
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
GBM_GRID = [{"num_leaves": nl, "n_estimators": ne} for nl in (4, 8, 16) for ne in (200, 400, 800)]
GBM_BASE = dict(objective="binary", learning_rate=0.03, min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, random_state=0, n_jobs=4, deterministic=True,
                force_row_wise=True, verbose=-1)
METHODS = ["KO/TKO", "Submission", "Decision"]
METHOD_FEATURES = ["a_ko_win_share", "a_sub_win_share", "a_kd15_car", "a_slpm_car", "a_sub15_car", "a_td15_car",
                   "a_ctrl_share_car", "a_str_acc_car", "a_debut", "a_n_fights", "a_age",
                   "b_finished_loss_share", "b_sapm_car", "b_str_def_car", "b_td_def_car", "b_debut",
                   "b_n_fights", "b_age", "d_elo", "rounds_scheduled", "weight_limit", "women", "is_title"]


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    picks = np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1)).astype(float))
    return {"n": int(len(y)), "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "brier": float(((p - y) ** 2).mean()), "accuracy": float(picks.mean())}


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# --------------------------------------------------------------------------
# Win models. Each gives a logit (log-odds) for "fighter a wins" on a row.
# --------------------------------------------------------------------------
class LogitWin:
    """Logistic regression on differences, no intercept.

    With no intercept, swapping the two fighters flips the sign of every
    difference and therefore of the logit, so P(a wins) + P(b wins) = 1 exactly.
    Features are divided by their spread (scale_) so each weight is "logit
    points per typical difference" - directly comparable across features.
    """
    kind = "logreg"

    def __init__(self, features, C=1.0):
        self.features, self.C = list(features), C

    def _X(self, rows):
        return rows[self.features].fillna(0.0).to_numpy(float)   # missing comparison -> 0 ("even")

    def fit(self, rows):
        X = self._X(rows)
        self.scale_ = np.sqrt((X ** 2).mean(axis=0))
        self.scale_[self.scale_ == 0] = 1.0
        lr = LogisticRegression(C=self.C, fit_intercept=False, max_iter=5000)
        lr.fit(X / self.scale_, rows.a_won.to_numpy())
        self.coef_ = lr.coef_[0]
        return self

    def row_logit(self, rows):
        return (self._X(rows) / self.scale_) @ self.coef_

    def contributions(self, rows) -> np.ndarray:
        """Per-feature logit points for each row; they add up to the row's logit."""
        return (self._X(rows) / self.scale_) * self.coef_


class EloFormula:
    """Baseline A: Elo's own expected score, no fitting."""
    kind = "elo"
    features = ["d_elo"]

    def fit(self, rows):
        return self

    def row_logit(self, rows):
        return rows.d_elo.to_numpy(float) * math.log(10) / 400.0


class GBMWin:
    kind = "lightgbm"

    def __init__(self, features=GBM_FEATURES, **params):
        self.features, self.params = list(features), {**GBM_BASE, **params}

    def fit(self, rows):
        self.model_ = lgb.LGBMClassifier(**self.params).fit(rows[self.features], rows.a_won.astype(int))
        return self

    def row_logit(self, rows):
        return self.model_.predict(rows[self.features], raw_score=True)


def bout_logit(model, rows: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """One logit per bout for 'red wins', symmetric by construction.

    Each bout has two rows (a = red, a = blue). We average the red row's logit
    with minus the blue row's, so the answer can't depend on corner order.
    For the logistic model the two are already identical.
    """
    red = rows[rows.a_corner == "red"].set_index("fight_id")
    blue = rows[rows.a_corner == "blue"].set_index("fight_id").loc[red.index]
    z = (model.row_logit(red) - model.row_logit(blue)) / 2.0
    return pd.Series(z, index=red.index), red.a_won


def fit_temperature(z, y) -> float:
    """Temperature scaling (Platt scaling without an intercept, which would break symmetry):
    p = sigmoid(z / T). T > 1 softens over-confident predictions, T < 1 sharpens timid ones."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    res = minimize_scalar(lambda lt: _ll(y, sigmoid(z / math.exp(lt))).mean(), bounds=(-2, 2), method="bounded")
    return float(math.exp(res.x))


# --------------------------------------------------------------------------
# Rolling yearly checks inside the training years
# --------------------------------------------------------------------------
def rolling_cv(make_model, rows: pd.DataFrame, start: str = TRAIN_START, years=CV_YEARS) -> float:
    """Pooled log loss over CV years; each year scored by a model trained only on earlier years."""
    tot, n = 0.0, 0
    for Y in years:
        tr = rows[(rows.date >= start) & (rows.date.dt.year < Y)]
        va = rows[rows.date.dt.year == Y]
        z, y = bout_logit(make_model().fit(tr), va)
        tot += _ll(y.to_numpy(), sigmoid(z.to_numpy())).sum()
        n += len(y)
    return tot / n


class _FastFolds:
    """Pre-cut numpy folds so forward selection (thousands of small fits) runs quickly."""

    def __init__(self, rows, cols, start, years=CV_YEARS):
        X = rows[cols].fillna(0.0).to_numpy(float)
        y = rows.a_won.to_numpy(float)
        yr = rows.date.dt.year.to_numpy()
        red = (rows.a_corner == "red").to_numpy()
        ok = (rows.date >= start).to_numpy()
        self.folds = [(X[ok & (yr < Y)], y[ok & (yr < Y)], X[(yr == Y) & red], y[(yr == Y) & red]) for Y in years]
        self.col = {c: i for i, c in enumerate(cols)}

    def score(self, cols, C=1.0) -> float:
        if not cols:
            return math.log(2)
        idx = [self.col[c] for c in cols]
        tot, n = 0.0, 0
        for Xtr, ytr, Xva, yva in self.folds:
            A = Xtr[:, idx]
            s = np.sqrt((A ** 2).mean(axis=0)); s[s == 0] = 1.0
            w = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(A / s, ytr).coef_[0]
            tot += _ll(yva, sigmoid((Xva[:, idx] / s) @ w)).sum(); n += len(yva)
        return tot / n


def forward_select(rows, start=TRAIN_START, verbose=True) -> tuple[list[str], list[dict]]:
    """Add one difference at a time, always the one that most improves the rolling log loss."""
    ff = _FastFolds(rows, DIFF, start)
    chosen, best, path = [], math.log(2), []
    while len(chosen) < SELECT_MAX:
        scores = {c: ff.score(chosen + [c]) for c in DIFF if c not in chosen}
        c = min(scores, key=scores.get)
        if best - scores[c] < SELECT_MIN_GAIN:
            path.append({"step": len(chosen) + 1, "feature": c, "cv_log_loss": scores[c], "added": False})
            break
        chosen.append(c); best = scores[c]
        path.append({"step": len(chosen), "feature": c, "cv_log_loss": best, "added": True})
        if verbose:
            print(f"  + {c:28s} rolling log loss {best:.4f}")
    return chosen, path


def tune_C(rows, features, start=TRAIN_START) -> tuple[float, dict]:
    ff = _FastFolds(rows, features, start)
    res = {C: ff.score(features, C) for C in C_GRID}
    return min(res, key=res.get), res


# --------------------------------------------------------------------------
# Method of victory
# --------------------------------------------------------------------------
def method_frame(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["weight_limit"] = rows.division.str.replace("Women's ", "", regex=False).map(WEIGHT_LIMITS)
    out["women"] = (rows.gender == "F").astype(float)
    out["is_title"] = rows.is_title.astype(float)
    return out[METHOD_FEATURES]


def make_method_model(C=1.0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000))


def method_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows seen from the winner's side, for bouts won by KO/TKO, submission or decision."""
    return rows[rows.method6.isin(["a_ko", "a_sub", "a_dec"])]


def method_label(rows):
    return rows.method6.map({"a_ko": "KO/TKO", "a_sub": "Submission", "a_dec": "Decision"})


def method_proba(model, rows) -> np.ndarray:
    """P(KO/TKO, Submission, Decision | fighter a wins), columns in METHODS order."""
    p = model.predict_proba(method_frame(rows))
    order = [list(model.classes_).index(m) for m in METHODS]
    return p[:, order]


def method_cv(rows, C, start=TRAIN_START) -> float:
    tot, n = 0.0, 0
    for Y in CV_YEARS:
        tr = method_rows(rows[(rows.date >= start) & (rows.date.dt.year < Y)])
        va = method_rows(rows[rows.date.dt.year == Y])
        m = make_method_model(C).fit(method_frame(tr), method_label(tr))
        p = method_proba(m, va)
        idx = method_label(va).map({k: i for i, k in enumerate(METHODS)}).to_numpy()
        tot += -np.log(np.clip(p[np.arange(len(idx)), idx], 1e-6, 1)).sum(); n += len(idx)
    return tot / n


# --------------------------------------------------------------------------
# Putting it together: probabilities for bouts
# --------------------------------------------------------------------------
def predict_bouts(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """For each bout (rows from both sides): P(red wins) and the six outcomes.

    red_ko = P(red wins) x P(KO/TKO | red wins), and so on, so the six add up to 1.
    """
    z, _ = bout_logit(bundle["win"], rows)
    p_red = sigmoid(z / bundle["temperature"])
    red = rows[rows.a_corner == "red"].set_index("fight_id").loc[z.index]
    blue = rows[rows.a_corner == "blue"].set_index("fight_id").loc[z.index]
    mr, mb = method_proba(bundle["method"], red), method_proba(bundle["method"], blue)
    out = pd.DataFrame({"p_red": p_red}, index=z.index)
    out["red_ko"], out["red_sub"], out["red_dec"] = (p_red[:, None] * mr).T
    out["blue_dec"], out["blue_sub"], out["blue_ko"] = ((1 - p_red)[:, None] * mb[:, ::-1]).T
    out["logit"] = z.values
    return out


def training_rows(mt: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    """Labelled rows (both sides) with start <= date < end. end=None means 'up to today'."""
    m = mt.a_won.notna() & (mt.date >= start)
    if end is not None:
        m &= mt.date < end
    return mt[m]


def yearly_comparison(lab, selected, C_main, gbm_params, years=range(2015, 2024)) -> list[dict]:
    """Logistic vs LightGBM vs a 50/50 blend, one year at a time (each trained on earlier years only)."""
    out = []
    for Y in years:
        tr = lab[(lab.date >= TRAIN_START) & (lab.date.dt.year < Y)]
        va = lab[lab.date.dt.year == Y]
        zl, y = bout_logit(LogitWin(selected, C_main).fit(tr), va)
        zg, _ = bout_logit(GBMWin(GBM_FEATURES, **gbm_params).fit(tr), va)
        y = y.to_numpy()
        out.append({"year": Y, "n": int(len(y)), "logreg": float(_ll(y, sigmoid(zl)).mean()),
                    "lightgbm": float(_ll(y, sigmoid(zg)).mean()),
                    "blend": float(_ll(y, sigmoid((zl.to_numpy() + zg.to_numpy()) / 2)).mean())})
    return out


def make_win(spec: dict):
    if spec["kind"] == "logreg":
        return LogitWin(spec["features"], spec["C"])
    if spec["kind"] == "lightgbm":
        return GBMWin(spec["features"], **spec["params"])
    return EloFormula()


def ensure_upstream() -> None:
    """Run Steps 1-3 if their outputs are missing (so a fresh clone works end to end)."""
    if not (PROCESSED / "fights.parquet").exists():
        from . import backfill, clean
        clean.build_all()
        backfill.main([])                    # results newer than the ufcstats data, from Wikipedia
    if not (PROCESSED / "elo_params.json").exists():
        from . import elo
        elo.main()
    if not (PROCESSED / "model_table.parquet").exists():
        from . import features
        features.main()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ensure_upstream()
    mt = pd.read_parquet(PROCESSED / "model_table.parquet")
    lab = mt[mt.a_won.notna()]
    train_cv = lab[lab.date < VALID_START]           # everything the rolling checks may see
    log = {}

    print("1) Forward selection for the main logistic model (rolling checks 2015-2022)...")
    selected, path = forward_select(train_cv)
    C_main, C_main_grid = tune_C(train_cv, selected)
    C_full, C_full_grid = tune_C(train_cv, DIFF)
    log.update(selected=selected, path=path, C_main=C_main, C_main_grid=C_main_grid,
               C_full=C_full, C_full_grid=C_full_grid)

    print("2) Training-window start...")
    starts = {s: _FastFolds(train_cv, selected, s).score(selected, C_main) for s in TRAIN_START_OPTIONS}
    log["starts"] = starts
    print("   ", {k[:4]: round(v, 4) for k, v in starts.items()}, f"(using {TRAIN_START[:4]})")

    print("3) LightGBM settings...")
    gbm_scores = []
    for g in GBM_GRID:
        s = rolling_cv(lambda g=g: GBMWin(GBM_FEATURES, **g), train_cv)
        gbm_scores.append({**g, "cv_log_loss": s})
        print(f"   {g} -> {s:.4f}")
    gbm_best = min(gbm_scores, key=lambda r: r["cv_log_loss"])
    gbm_params = {k: gbm_best[k] for k in ("num_leaves", "n_estimators")}
    log["gbm_grid"] = gbm_scores

    cv_summary = {
        "Baseline A: Elo formula": rolling_cv(EloFormula, train_cv),
        "Baseline B: logistic on Elo diff": _FastFolds(train_cv, ["d_elo"], TRAIN_START).score(["d_elo"], 1.0),
        f"Main: logistic, {len(selected)} features": _FastFolds(train_cv, selected, TRAIN_START).score(selected, C_main),
        "Full: logistic, all 60 features": _FastFolds(train_cv, DIFF, TRAIN_START).score(DIFF, C_full),
        "Challenger: LightGBM": gbm_best["cv_log_loss"],
    }
    log["cv_summary"] = cv_summary

    print("   Year by year, 2015-2023 (each year scored by a model trained only on earlier years)...")
    log["yearly"] = yearly_comparison(lab, selected, C_main, gbm_params)

    print("4) Compare finished models on 2023...")
    tr = training_rows(mt, TRAIN_START, VALID_START)
    va = mt[(mt.split == "valid") & mt.a_won.notna()]
    specs = {
        "Baseline A: Elo formula": {"kind": "elo", "features": ["d_elo"]},
        "Baseline B: logistic on Elo diff": {"kind": "logreg", "features": ["d_elo"], "C": 1.0},
        f"Main: logistic, {len(selected)} features": {"kind": "logreg", "features": selected, "C": C_main},
        "Full: logistic, all 60 features": {"kind": "logreg", "features": DIFF, "C": C_full},
        "Challenger: LightGBM": {"kind": "lightgbm", "features": GBM_FEATURES, "params": gbm_params},
    }
    fitted, zs, valid = {}, {}, {}
    for name, spec in specs.items():
        fitted[name] = make_win(spec).fit(tr)
        z, y = bout_logit(fitted[name], va)
        zs[name] = z
        valid[name] = metrics(y, sigmoid(z))
    y_va = y.to_numpy()

    # 2023 gains over the main model, with the bootstrap noise within 2023 (for the record)
    main_name = f"Main: logistic, {len(selected)} features"
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(y_va), size=(2000, len(y_va)))
    ll = {k: _ll(y_va, sigmoid(z.to_numpy())) for k, z in zs.items()}
    comparisons = {}
    for rival in ("Full: logistic, all 60 features", "Challenger: LightGBM"):
        diff = ll[main_name] - ll[rival]                        # > 0 means the rival is better
        se = float(diff[boot].mean(axis=1).std())
        comparisons[rival] = {"gain_vs_main": float(diff.mean()), "bootstrap_se": se,
                              "beats_main_beyond_noise": bool(diff.mean() > se)}
    by_kind = {"logreg": main_name, "logreg_full": "Full: logistic, all 60 features", "lightgbm": "Challenger: LightGBM"}
    chosen_name = by_kind[CHOSEN_KIND]                                   # see module docstring
    chosen_spec = specs[chosen_name]
    temps = {name: fit_temperature(z.to_numpy(), y_va) for name, z in zs.items()}   # one T per model, fit on 2023
    T = temps[chosen_name]
    for name in dict.fromkeys([main_name, chosen_name]):
        valid[f"{name} + calibration (T={temps[name]:.2f}, fit on 2023)"] = metrics(y_va, sigmoid(zs[name] / temps[name]))
    log.update(valid=valid, comparisons=comparisons, chosen=chosen_name, preregistered=main_name,
               temperature=T, temperatures=temps)
    print(f"   chosen: {chosen_name}; temperature T = {T:.3f}")

    print("5) Method-of-victory model...")
    m_scores = {C: method_cv(train_cv, C) for C in [0.01, 0.03, 0.1, 0.3, 1.0]}
    C_meth = min(m_scores, key=m_scores.get)
    mtr = method_rows(tr)
    method_model = make_method_model(C_meth).fit(method_frame(mtr), method_label(mtr))
    freq = method_label(mtr).value_counts(normalize=True).reindex(METHODS).to_numpy()
    eval_bundle = {"name": "logreg-calibrated" if chosen_spec["kind"] == "logreg" else "lightgbm-calibrated",
                   "spec": chosen_spec, "win": fitted[chosen_name], "temperature": T, "method": method_model,
                   "method_C": C_meth, "train_window": [TRAIN_START, VALID_START], "calibrated_on": VALID_START[:4],
                   "train_max_date": str(tr.date.max().date()), "n_train_bouts": int(len(tr) // 2)}
    six = predict_bouts(eval_bundle, va)
    red_va = va[va.a_corner == "red"].set_index("fight_id").loc[six.index]
    cols6 = {"a_ko": "red_ko", "a_sub": "red_sub", "a_dec": "red_dec", "b_dec": "blue_dec", "b_sub": "blue_sub", "b_ko": "blue_ko"}
    has6 = red_va.method6.isin(cols6.keys())
    p_true = np.array([six.loc[f, cols6[m]] for f, m in zip(red_va.index[has6], red_va.method6[has6])])
    base6 = pd.DataFrame({"red_ko": six.p_red * freq[0], "red_sub": six.p_red * freq[1], "red_dec": six.p_red * freq[2],
                          "blue_dec": (1 - six.p_red) * freq[2], "blue_sub": (1 - six.p_red) * freq[1],
                          "blue_ko": (1 - six.p_red) * freq[0]})
    p_base = np.array([base6.loc[f, cols6[m]] for f, m in zip(red_va.index[has6], red_va.method6[has6])])
    mva = method_rows(va)
    pm = method_proba(method_model, mva)
    log["method"] = {
        "C": C_meth, "cv": m_scores, "train_shares": dict(zip(METHODS, freq.round(4).tolist())),
        "valid_cond_log_loss": float(-np.log(pm[np.arange(len(mva)), method_label(mva).map(METHODS.index).to_numpy()]).mean()),
        "valid_cond_log_loss_baseline": float(-np.log(freq[method_label(mva).map(METHODS.index).to_numpy()]).mean()),
        "valid_six_log_loss": float(-np.log(np.clip(p_true, 1e-6, 1)).mean()),
        "valid_six_log_loss_baseline": float(-np.log(np.clip(p_base, 1e-6, 1)).mean()),
        "valid_pred_shares": dict(zip(METHODS, pm.mean(axis=0).round(4).tolist())),
        "valid_actual_shares": method_label(mva).value_counts(normalize=True).reindex(METHODS).round(4).to_dict(),
        "n_valid": int(len(mva)),
    }

    print("6) Refit the same recipe on every bout to date for live predictions...")
    allrows = training_rows(mt, TRAIN_START, None)
    prod_bundle = {**eval_bundle, "win": make_win(chosen_spec).fit(allrows),
                   "method": make_method_model(C_meth).fit(method_frame(method_rows(allrows)),
                                                           method_label(method_rows(allrows))),
                   "train_window": [TRAIN_START, str(allrows.date.max().date())],
                   "train_max_date": str(allrows.date.max().date()), "n_train_bouts": int(len(allrows) // 2)}

    MODELS.mkdir(parents=True, exist_ok=True)
    # challengers, trained on exactly the same years, for the Step 5 comparison on 2024+
    joblib.dump({"train_window": [TRAIN_START, VALID_START],
                 "models": {name: fitted[name] for name in specs},
                 "blend": [main_name, "Challenger: LightGBM"], "temperatures": temps,
                 "preregistered": main_name, "chosen": chosen_name},
                MODELS / "challengers.joblib")
    joblib.dump(eval_bundle, MODELS / "eval_bundle.joblib")
    joblib.dump(prod_bundle, MODELS / "prod_bundle.joblib")
    coef = None
    if chosen_spec["kind"] == "logreg":
        coef = pd.DataFrame({"feature": chosen_spec["features"],
                             "label": [feature_label(f) for f in chosen_spec["features"]],
                             "group": [feature_group(f) for f in chosen_spec["features"]],
                             "weight_eval": eval_bundle["win"].coef_, "scale_eval": eval_bundle["win"].scale_,
                             "weight_prod": prod_bundle["win"].coef_, "scale_prod": prod_bundle["win"].scale_})
        coef = coef.reindex(coef.weight_eval.abs().sort_values(ascending=False).index)
        coef.to_csv(REPORTS / "logreg_coefficients.csv", index=False)
    info = {"name": eval_bundle["name"], "chosen": chosen_name, "spec": {k: v for k, v in chosen_spec.items()},
            "temperature": T, "train_start": TRAIN_START, "valid_year": VALID_START[:4], "test_from": TEST_START,
            "prod_train_window": prod_bundle["train_window"], "log": log}
    (MODELS / "model_info.json").write_text(json.dumps(info, indent=2, default=float))
    main_coef = pd.DataFrame({"label": [feature_label(f) for f in fitted[main_name].features],
                              "weight_eval": fitted[main_name].coef_})
    main_coef = main_coef.reindex(main_coef.weight_eval.abs().sort_values(ascending=False).index)
    write_report(log, coef, chosen_name, T, main_coef)


def write_report(log, coef, chosen_name, T, main_coef=None) -> None:
    L = ["# Model selection (Step 4)", "", "Generated by `python -m src.train`. The test years (2024+) are not used "
         "anywhere in this report; they are scored once in Step 5.", "",
         "## 1. Main logistic model: features picked one at a time",
         f"Rolling checks: for each year 2015-2022, train on {TRAIN_START[:4]}..previous year and score that year "
         f"(pooled log loss). Stop when a feature helps by less than {SELECT_MIN_GAIN}.", "",
         "| Step | Feature added | Rolling log loss |", "|---|---|---|"]
    for p in log["path"]:
        mark = "" if p["added"] else " (not added: gain too small)"
        L.append(f"| {p['step']} | {feature_label(p['feature'])}{mark} | {p['cv_log_loss']:.4f} |")
    L += ["", f"- Regularisation strength C chosen by the same checks: main C = {log['C_main']}, full C = {log['C_full']}.",
          "- Training-window start (main model, rolling log loss): "
          + ", ".join(f"{k[:4]}: {v:.4f}" for k, v in log["starts"].items())
          + f". Using {TRAIN_START[:4]}.", "",
          "## 2. All models on the rolling checks (2015-2022)", "", "| Model | Rolling log loss |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in log["cv_summary"].items()]
    L += ["", "## 3. Finished models on the 2023 validation year", "",
          "Trained on 2005-2022, scored on 2023. A coin flip scores log loss 0.6931.", "",
          "| Model | Bouts | Log loss | Brier | Accuracy |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['accuracy']:.1%} |" for k, v in log["valid"].items()]
    L += ["", "## 4. Choosing the dashboard's model", "",
          "My first rule was: another model replaces the main one if it beats it on 2023 by more than one "
          "bootstrap standard error. On 2023 alone:", ""]
    for r, c in log["comparisons"].items():
        L.append(f"- {r}: log-loss gain vs main = {c['gain_vs_main']:+.4f} (noise within 2023: +/- "
                 f"{c['bootstrap_se']:.4f})" + (" -> the rule says replace" if c["beats_main_beyond_noise"] else ""))
    L += ["", "That rule picked LightGBM, so before going further I checked every year 2015-2023 the same way "
          "(each year scored by models trained only on earlier years):", "",
          "| Year | Bouts | Logistic | LightGBM | 50/50 blend |", "|---|---|---|---|---|"]
    yr = pd.DataFrame(log["yearly"])
    L += [f"| {r.year} | {r.n} | {r.logreg:.4f} | {r.lightgbm:.4f} | {r.blend:.4f} |" for r in yr.itertuples()]
    w = yr.n / yr.n.sum()
    L += [f"| **All** | {yr.n.sum():,} | **{(yr.logreg * w).sum():.4f}** | **{(yr.lightgbm * w).sum():.4f}** | "
          f"**{(yr.blend * w).sum():.4f}** |", "",
          f"Over nine years logistic and LightGBM are tied; 2023 was LightGBM's best year by far. The bootstrap "
          "only measured noise inside 2023, not luck between years, so the rule was fooled. The blend beats "
          f"logistic in {int((yr.blend < yr.logreg).sum())} of 9 years and is the best of all three in "
          f"{int((yr.blend < yr[['logreg', 'lightgbm']].min(axis=1)).sum())} of 9, "
          f"but overall only by {(yr.logreg * w).sum() - (yr.blend * w).sum():.4f}.", "",
          f"**Pre-registered decision (made before any 2024+ data was scored): {log['preregistered']}.** Its every "
          "number can be explained, which is what the dashboard's walk-through needs. LightGBM and the blend stay as "
          "challengers and are scored on 2024+ in Step 5.", ""]
    if chosen_name != log["preregistered"]:
        L += [f"**Changed after the Step 5 test (2026-12-09): the dashboard now uses {chosen_name}.** On the test years "
              "it beat the pre-registered model by more than the noise, and the project's rule is to add complexity only "
              "when it measurably improves test log loss. Because this choice used the test years, that model's test "
              "score is slightly flattering; the pre-registered model's score stays the clean headline "
              "(see `reports/model_card.md`). It is still a logistic regression, so every prediction still splits "
              "exactly into per-feature contributions, which the dashboard groups into familiar stats.", ""]
    L += ["Calibration: one temperature per model, fit on 2023: "
          + ", ".join(f"{k} T = {v:.3f}" for k, v in log["temperatures"].items() if k in (log["preregistered"], chosen_name))
          + f". The dashboard uses T = {T:.3f} ({'softens' if T > 1 else 'sharpens'} its probabilities). The 2023 rows "
          "with calibration are in-sample for T, so the honest check is Step 5.", ""]
    if main_coef is not None:
        L += [f"## 5. What the models weigh (standardised weights)",
              "Weight = change in log-odds of winning for a typical-sized edge in that feature "
              "(positive = an edge here helps). Trained 2005-2022.", "",
              f"**{log['preregistered']}:**", "", "| Feature | Weight |", "|---|---|"]
        L += [f"| {r.label} | {r.weight_eval:+.3f} |" for r in main_coef.itertuples()]
    if coef is not None and chosen_name != log["preregistered"]:
        L += ["", f"**{chosen_name}** (20 largest of {len(coef)}; all in `reports/logreg_coefficients.csv`). "
              "Its weights are small because strong regularisation (C = "
              f"{log['C_full']}) spreads the credit across related features, e.g. the four versions of each rate:", "",
              "| Feature | Group | Weight |", "|---|---|---|"]
        L += [f"| {r.label} | {r.group} | {r.weight_eval:+.3f} |" for r in coef.head(20).itertuples()]
    m = log["method"]
    L += ["", "## 6. Method of victory", f"Multinomial logistic regression, C = {m['C']} (rolling checks). "
          "Predicts KO/TKO vs submission vs decision for the winner; times the win probability gives six outcomes.", "",
          f"- 2023, given the winner ({m['n_valid']} bouts): log loss {m['valid_cond_log_loss']:.4f} vs "
          f"{m['valid_cond_log_loss_baseline']:.4f} for always guessing the training shares {m['train_shares']}",
          f"- 2023, all six outcomes: log loss {m['valid_six_log_loss']:.4f} vs {m['valid_six_log_loss_baseline']:.4f} "
          "for win probability x training shares",
          f"- 2023 predicted shares {m['valid_pred_shares']} vs actual {m['valid_actual_shares']}"]
    (REPORTS / "model_selection.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    # Run via the importable module so saved models refer to src.train.LogitWin etc.,
    # not __main__.LogitWin (which nothing else could load).
    from src import train as _train
    _train.main()
