# Model card: Octagon IQ win model

*Analysis only, not betting advice.*

## What it is
- **Task:** before a UFC bout, estimate the chance each fighter wins, and how (KO/TKO, submission or decision).
- **Win model (dashboard):** logistic regression on the *differences* between the two fighters in 60 pre-fight measures, which the dashboard groups into 15 stats: Elo and record, Age, UFC debut, Strength of past opponents, Time since last fight, Size (height and reach), Stance, Striking output, Striking accuracy, Striking defense, Finishing power, Durability, Takedowns, Takedown defense, Control and submissions. No intercept, so it cannot favour a corner: swapping the fighters exactly swaps the probabilities. Strong regularisation (C = 0.003) keeps every weight small. Calibrated with one number, temperature T = 1.016, fit on 2023.
- **Every prediction can be explained exactly:** the answer is a sum of one push per measure, so the walk-through's group totals add up to the shown probability.
- **Method model:** multinomial logistic regression that splits each fighter's win chance into KO/TKO, submission and decision, so the six outcomes always add to 100%.
- **Elo rating:** K = 64, 1.5x faster for a fighter's first 3 UFC bouts, everyone starts at 1500 (tuned on 2005-2022).
- **Code:** `src/train.py` (models), `src/features.py` (inputs), `src/elo.py` (ratings), `src/evaluate.py` (this test).

## Data
- Every UFC bout since 1994 from ufcstats.com, via the Greco1899/scrape_ufc_stats snapshot of Nov 21, 2026.
- Fighters matched by ufcstats ID, never by name (except once, to attach betting odds; see `reports/odds_matching.md`).
- Betting odds from the Ultimate UFC Dataset (shortlikeafox / mdabbert), used only as a benchmark. The dataset does not document when before each fight its odds were taken.

## How it was built and tested
- **Training:** bouts 2005-2022. Features and settings chosen by rolling yearly checks inside those years.
- **Validation:** 2023, used to compare finished models and set the calibration number.
- **Test:** 1,552 decided bouts, 2024-01-13 to 2026-12-05, first scored on 2026-12-09.
- Every input uses only information available before the bout; automated tests check this (deleting later fights or scrambling a bout's own result changes nothing).
- **Two decisions, both on record** (`reports/model_selection.md`, `reports/test_run_log.json`):
  1. *Before the test*, a 7-feature logistic model was picked (Age, Elo, striking defense, debut, control time, reach, losses by finish). LightGBM had looked better on 2023 alone but tied over 2015-2023.
  2. *After the test*, the dashboard switched to the 60-feature logistic model, which beat the 7-feature model by 0.0082 log loss per bout (95% range 0.0029 to 0.0136). The project rule is to add complexity only when it measurably improves test log loss. Because the test was used for this choice, the 60-feature model's test score below is slightly flattering; the 7-feature score is the fully clean one. The next untouched check is the live record on fights after Nov 21, 2026.

## Results on the test years

| | Log loss | Brier | Accuracy |
|---|---|---|---|
| **Octagon IQ dashboard (60 features)** - chosen after the test | 0.6389 | 0.2240 | 64.0% |
| Pre-registered pick (7 features) - clean | 0.6471 | 0.2278 | 62.0% |
| Elo only (baseline) | 0.6785 | 0.2428 | 55.5% |
| Coin flip | 0.6931 | 0.2500 | 50% |

**Against the betting market** on the 996 test bouts that have odds (2024-01-13 to 2026-03-28): market log loss 0.5816 (accuracy 69.7%) vs Octagon IQ 0.6317 (65.0%) and the 7-feature pick 0.6403 (63.0%). **The market was better** (difference +0.0501 per bout, 95% range +0.0328 to +0.0674). This is expected: odds include news a stats model can't see (injuries, short-notice replacements, weight cuts, camp changes) and the views of many sharp bettors.

**Other findings:**
- LightGBM (gradient-boosted trees) scored about the same as the dashboard model (+0.0001 per bout, 95% range -0.0051 to +0.0053), so the explainable model loses nothing.
- The calibration number (T = 1.016) slightly hurt on the test years: without it the model scored 0.0003 better per bout. Left as is, because T was fixed on 2023 before the test.

Charts: `reports/calibration.png`, `reports/group_importance.png`, `reports/feature_weights.png`. Full tables: `reports/evaluation.md`.

## Limitations
- It only knows what is in the official stats: no injuries, short notice, weight-cut trouble, layoffs' causes, camp changes, or style match-ups beyond the numbers.
- Debuting fighters have no UFC history, so their predictions lean on age, reach and an average-newcomer default.
- Missing reach or height is filled from similar-weight fighters, not measured.
- 19 of the 60 weights point the opposite way from their feature on its own (e.g. UFC win rate), because related features share the credit. That is why the dashboard explains predictions by groups of related stats rather than single features.
- Women's divisions and heavyweight have fewer bouts, so their estimates are noisier.
- About one test bout in four in 2024 has no odds in the source, and odds stop in March 2026, so the market comparison covers fewer bouts than the main test.
- Judging is noisy: close decisions are close to coin flips for any model.
- Accuracy near 64% means it is wrong about 1 time in 3. Read the percentages as uncertainty, not verdicts.

## Use
- Intended for learning about what predicts fight outcomes and for explaining a prediction step by step.
- **Not** for gambling. Odds appear only to measure the model against the strongest public forecaster.
- Fighters are real people; a low percentage is a statistical estimate, not a judgement of anyone.