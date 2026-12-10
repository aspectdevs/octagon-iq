"""Tests for the models in src/train.py."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED, TEST_START, VALID_START
from src.train import (MODELS, GBMWin, LogitWin, bout_logit, fit_temperature, predict_bouts, sigmoid,
                       training_rows)


def _toy_rows(n=400, seed=0):
    """A tiny two-sided table: each bout once from red's side and once from blue's (mirrored)."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    y = (rng.random(n) < sigmoid(d @ np.array([1.0, -0.5, 0.2]))).astype(float)
    red = pd.DataFrame(d, columns=["d_x", "d_y", "d_z"]).assign(fight_id=[f"f{i}" for i in range(n)],
                                                                a_corner="red", a_won=y)
    blue = red.copy()
    blue[["d_x", "d_y", "d_z"]] *= -1
    blue["a_corner"], blue["a_won"] = "blue", 1 - y
    return pd.concat([red, blue], ignore_index=True)


def test_logistic_is_exactly_symmetric():
    rows = _toy_rows()
    m = LogitWin(["d_x", "d_y", "d_z"]).fit(rows)
    red, blue = rows[rows.a_corner == "red"], rows[rows.a_corner == "blue"]
    np.testing.assert_allclose(m.row_logit(red), -m.row_logit(blue))     # P(red) + P(blue) = 1
    # contributions add up to the logit (the dashboard's walk-through relies on this)
    np.testing.assert_allclose(m.contributions(red).sum(axis=1), m.row_logit(red))


def test_bout_logit_doesnt_depend_on_corner_labels():
    rows = _toy_rows()
    rows["a_elo"] = rows["b_elo"] = rows["a_n_fights"] = rows["b_n_fights"] = 0.0
    m = GBMWin(["d_x", "d_y", "d_z"], n_estimators=50, num_leaves=4).fit(rows)
    z, _ = bout_logit(m, rows)
    swapped = rows.assign(a_corner=rows.a_corner.map({"red": "blue", "blue": "red"}))
    z2, _ = bout_logit(m, swapped)
    np.testing.assert_allclose(z.values, -z2.loc[z.index].values)


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(1)
    z = rng.normal(scale=2.0, size=50_000)
    y = (rng.random(z.size) < sigmoid(z / 1.5)).astype(float)
    assert fit_temperature(z, y) == pytest.approx(1.5, rel=0.05)


def test_training_rows_respects_end_date():
    mt = pd.DataFrame({"date": pd.to_datetime(["2022-12-31", "2023-01-01", "2024-02-02"]), "a_won": [1.0, 0.0, 1.0]})
    assert training_rows(mt, "2005-01-01", VALID_START).date.max() < pd.Timestamp(VALID_START)
    assert len(training_rows(mt, "2005-01-01", None)) == 3


needs_models = pytest.mark.skipif(not (MODELS / "eval_bundle.joblib").exists(), reason="run `python -m src.train` first")


@needs_models
def test_eval_model_never_saw_2023_or_later():
    b = joblib.load(MODELS / "eval_bundle.joblib")
    assert pd.Timestamp(b["train_max_date"]) < pd.Timestamp(VALID_START)
    assert b["train_window"] == ["2005-01-01", VALID_START]
    ch = joblib.load(MODELS / "challengers.joblib")
    assert ch["train_window"][1] == VALID_START


@needs_models
def test_main_model_uses_only_differences():
    b = joblib.load(MODELS / "eval_bundle.joblib")
    if b["spec"]["kind"] == "logreg":
        assert all(f.startswith("d_") for f in b["spec"]["features"])


@needs_models
def test_six_outcomes_add_up_and_mirror():
    b = joblib.load(MODELS / "eval_bundle.joblib")
    mt = pd.read_parquet(PROCESSED / "model_table.parquet")
    va = mt[(mt.date >= VALID_START) & (mt.date < TEST_START)]
    out = predict_bouts(b, va)
    six = out[["red_ko", "red_sub", "red_dec", "blue_dec", "blue_sub", "blue_ko"]]
    np.testing.assert_allclose(six.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(out[["red_ko", "red_sub", "red_dec"]].sum(axis=1), out.p_red, atol=1e-9)
    assert ((out.p_red > 0) & (out.p_red < 1)).all()
    # swapping corners swaps the outcomes
    sw = va.assign(a_corner=va.a_corner.map({"red": "blue", "blue": "red"}))
    out2 = predict_bouts(b, sw).loc[out.index]
    np.testing.assert_allclose(out2.p_red, 1 - out.p_red, atol=1e-9)
    np.testing.assert_allclose(out2.red_ko, out.blue_ko, atol=1e-9)


# ---------------------------------------------------------------- the walk-through's groups
def test_every_feature_is_in_exactly_one_group():
    from src.features import FEATURES, FEATURE_GROUPS, feature_group
    members = [m for _, _, ms in FEATURE_GROUPS for m in ms]
    assert len(members) == len(set(members))                       # no base feature in two groups
    groups = {feature_group(f"d_{f}") for f in FEATURES}
    assert groups == {g for g, _, _ in FEATURE_GROUPS}             # every group is used
    assert feature_group("d_slpm_l3") == feature_group("d_slpm_car") == "Striking output"
    assert feature_group("d_minutes_car") == feature_group("d_win_rate") == "Elo and record"


@needs_models
def test_group_totals_add_up_to_the_prediction():
    from src.features import feature_group
    b = joblib.load(MODELS / "eval_bundle.joblib")
    mt = pd.read_parquet(PROCESSED / "model_table.parquet")
    red = mt[(mt.date >= VALID_START) & (mt.date < TEST_START) & (mt.a_corner == "red")].head(50)
    C = pd.DataFrame(b["win"].contributions(red), columns=b["win"].features)
    G = C.T.groupby(feature_group).sum().T
    np.testing.assert_allclose(G.sum(axis=1), b["win"].row_logit(red))


@needs_models
def test_both_decisions_are_kept():
    b = joblib.load(MODELS / "eval_bundle.joblib")
    ch = joblib.load(MODELS / "challengers.joblib")
    pre = ch["models"][ch["preregistered"]]
    assert len(pre.features) < len(b["win"].features)              # dashboard = bigger model, pre-registered kept
    assert ch["temperatures"][ch["chosen"]] == pytest.approx(b["temperature"])
    assert ch["preregistered"] in ch["temperatures"]


@needs_models
def test_each_group_push_tracks_the_stat_the_panel_shows():
    """The walk-through shows one value per group; its push should clearly move with that value,
    so a reader never sees e.g. 'better record -> minus points' without a visible reason."""
    from src.features import FEATURE_GROUPS, feature_group
    from src.train import TRAIN_START
    b = joblib.load(MODELS / "eval_bundle.joblib")
    mt = pd.read_parquet(PROCESSED / "model_table.parquet")
    tr = training_rows(mt, TRAIN_START, VALID_START)
    tr = tr[tr.a_corner == "red"]
    G = pd.DataFrame(b["win"].contributions(tr), columns=b["win"].features, index=tr.index).T.groupby(feature_group).sum().T
    for label, shown, _ in FEATURE_GROUPS:
        r = np.corrcoef(G[label], tr[f"d_{shown}"].fillna(0))[0, 1]
        assert abs(r) > 0.25, (label, r)
