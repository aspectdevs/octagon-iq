# Octagon IQ

A UFC fight-prediction project built on real fight data: every UFC bout since 1994, an Elo
rating, 60 pre-fight comparisons, a calibrated logistic regression, an honest test on fights the
model never saw, and a dashboard that shows the next card. *Analysis only, not betting advice.*

**Live dashboard: <https://aspectdevs.github.io/octagon-iq/>** (refreshed every Wednesday by
[GitHub Actions](#weekly-refresh)).

## Status

| Step | What | State |
|---|---|---|
| 1 | Ingest + clean the raw data | done |
| 2 | Elo ratings | done |
| 3 | Pre-fight features (with leakage tests) | done |
| 4 | Models (baselines, logistic regression, LightGBM, calibration, method of victory) | done |
| 5 | Honest evaluation on 2024+ (incl. betting-market benchmark) | done: see [model card](reports/model_card.md) |
| 6 | Export predictions for the dashboard (`web/data/predictions.json`) | done |
| 7 | Connect the dashboard (`web/index.html` renders from the JSON) | done: see [screenshots](#the-dashboard) |
| 8 | Weekly automation + deploy (GitHub Actions + GitHub Pages) | done: see [Weekly refresh](#weekly-refresh) |
| + | Backup results from Wikipedia when the ufcstats data stalls | done: see [Data](#data), [reports/backfill.md](reports/backfill.md) |
| + | Live record: saved predictions graded against real results | done: see [reports/live_record.md](reports/live_record.md); first graded card: UFC 335 (12 Dec 2026) |
| + | Fighters page: every UFC fighter, past and present, with champions, search and photos | done: see [Fighters page](#fighters-page), [reports/fighters.md](reports/fighters.md) |
| + | Betting page and a new look ("fight-night broadcast") | done: see [The dashboard](#the-dashboard) |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
python -m src.ingest      # get the raw CSVs (downloads from GitHub if data/raw/ufc_data is empty)
python -m src.clean       # build the tidy tables in data/processed/ and reports/data_report.md
python -m src.backfill    # results newer than the ufcstats data, from Wikipedia -> reports/backfill.md
python -m src.elo         # tune + replay Elo ratings -> reports/elo_report.md
python -m src.features    # pre-fight features + two-sided model table -> reports/features_report.md
python -m src.train       # choose, train + calibrate models -> models/, reports/model_selection.md
                          # (runs the steps above first if their outputs are missing)
python -m src.odds        # betting odds (benchmark only) matched to our bouts -> reports/odds_matching.md
python -m src.evaluate    # the one honest test on 2024+ -> reports/evaluation.md, model_card.md, charts
python -m src.upcoming   # the next card + current odds, names matched to ufcstats IDs -> reports/upcoming_matching.md
python -m src.export     # everything the dashboard shows -> web/data/predictions.json, reports/upcoming_predictions.md
                         # (runs src.evaluate first if its outputs are missing or older than the model)
python -m src.live       # grade saved predictions against results -> reports/live_record.md (src.export does this too)
python -m src.roster     # every UFC fighter, the roster, champions and photos -> web/data/fighters.json, reports/fighters.md
python -m pytest          # parsing, data-integrity, Elo, leakage, odds, export and model tests
```

From a fresh clone, two commands do everything:

```powershell
python -m src.train
python -m src.export
```

Then open the dashboard (it has to be served: browsers refuse to `fetch()` a file opened straight
from disk):

```powershell
python -m http.server 8765 --directory web
```

and go to <http://localhost:8765>.

## Data

- **Fights and fighters:** [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats)
  (GPL-3.0), which scrapes the official stats site ufcstats.com. Its refreshes stopped after
  22 November 2026 (ufcstats.com now puts automated visitors behind a browser check, which this
  project doesn't try to get around). The weekly run keeps pulling the CSVs, so the detailed stats
  arrive as soon as the source resumes.
- **Backup results (`src/backfill.py`):** until then, each completed event newer than the ufcstats
  data is read from its Wikipedia page's Results section (winner, method, round, time), names are
  matched to ufcstats IDs with the card rules below, and the bouts are added as bouts *without*
  detailed stats. They count for Elo, records, streaks, finishes and time since the last fight; the
  career and recent-form striking and grappling rates don't change (the last-3 and last-5 versions
  rest on one fewer bout with stats). An event is only used once every bout on it has a result.
  When ufcstats catches up, its rows replace the backup ones. Every bout and name match is in
  [reports/backfill.md](reports/backfill.md). The dashboard says which events came from Wikipedia,
  and lists any completed event with no results at all (from Wikipedia's "Past events" table,
  once it is more than 2 days old).
- Fighters are identified by the ID in their ufcstats URL, never by name.
- `data/reference/name_aliases.csv` lists hand-checked misspellings; every same-name decision
  the cleaner makes is written to `reports/duplicate_name_assignments.csv` for review.
  `data/reference/duplicate_name_overrides.csv` (columns `name,fight_id,fighter_url`) can
  overrule any of them.
- A bout name with no fighter profile stops the run, except in the last 45 days: the source's
  fighter list can lag a debut by a few days, so that bout is left out for now (named in
  [reports/data_report.md](reports/data_report.md)) and included once the profile appears.
- **Betting odds (benchmark only):** [Ultimate UFC Dataset](https://github.com/shortlikeafox/ultimate_ufc_dataset)
  (Apache-2.0; CC BY 4.0 on Kaggle). Used only to measure the model against the betting market.
  `ufcscraper` was the first choice, but it needs ufcstats.com (now behind a bot check) and a scripted
  browser visiting BestFightOdds page by page. The dataset doesn't say how long before each fight its
  odds were taken. This is the one place fighters are matched by name (date + name similarity);
  every match decision is summarised in `reports/odds_matching.md`. *Analysis only, not betting advice.*
- **The next card:** Wikipedia ("List of UFC events" for the next scheduled event, then that event's
  page for the bouts), read through the official MediaWiki API. Text under CC BY-SA 4.0.
- **Current odds:** the BestFightOdds front page (its robots.txt allows it), at most one request
  every 6 hours, cached in `data/raw/upcoming/`. For each fighter we keep the median price across the
  sportsbooks that quote both fighters. *Analysis only, not betting advice.*
- Card names are matched to ufcstats IDs: a similar name (at least 0.90), the same surname with a
  short form of the first name (Chris / Christopher, "Jr." ignored), or the same name parts in another
  order (Park Jun-yong / JunYong Park). Fighters with a recent UFC bout come first, then ufcstats
  profiles with no bouts yet (signed debutants), then a fighter whose last bout was in the same weight
  class (the UFC has a flyweight and a middleweight Bruno Silva). Every decision is in
  `reports/upcoming_matching.md`; `data/reference/upcoming_overrides.csv` (`name,fighter_id`, or
  `new`) can overrule one.
- **Start time:** none of these sources publish it (Wikipedia and BestFightOdds give only the date,
  and UFC.com's terms forbid automated access), so it is typed in by hand, optionally, in
  `data/reference/event_times.csv`: one line per event, `event_date,start_time,time_zone,what,source`,
  for example `2026-12-12,9:00 PM,ET,Main card,news listings`. Times can be `9:00 PM` or `21:00`;
  zones ET, CT, MT, PT, UTC (daylight saving is handled) or a name like `Asia/Riyadh`. The date is the
  local date where the time is given. A test checks every line, and a bad line is ignored and reported
  rather than shown.

### Fighters page

`src/roster.py` builds `web/data/fighters.json`, which the Fighters page loads when it is opened:

- **Every fighter with a UFC bout** (2,799 as of December 2026, back to UFC 1), with UFC record,
  division, stance, height, reach, age, Elo rating and peak, and career rates (strikes landed and
  absorbed per minute, accuracy, takedowns and submission attempts per 15 minutes, takedown defense),
  all computed from the same ufcstats tables as the model. UFC bouts only.
- **Current roster and champions:** Wikipedia's "List of current UFC fighters" (one MediaWiki API
  request; CC BY-SA 4.0). Names are matched to ufcstats IDs: an exact name that belongs to one fighter
  is taken as is, anything else goes through the card's matcher. Roster names with no ufcstats
  profile yet are listed without stats.
- **Photos:** freely licensed images on Wikimedia Commons only (CC BY, CC BY-SA, CC0 or public
  domain), with author and licence on each fighter's sheet. For each fighter, in order: the lead image
  of their Wikipedia article (an article only counts if its short description says "martial artist",
  so a politician with the same name is skipped), their Wikidata photo (one query for every MMA
  fighter on Wikidata; matched by the article, the UFC athlete ID or a name only one fighter has), or a
  file in their Commons category that names them and no one else. A photo must be at least 360 px on
  its short side. Wide or smaller photos, and every champion's photo, are downloaded once at 500 px to
  check that they are sharp and to find the face: the person is the largest skin-coloured area high in
  the frame (standard YCbCr skin bounds, wide enough for dark skin under coloured arena light), and
  the face is the top of it on its centre line (so raised arms don't count). The page then
  places the photo so the face sits in the middle across and a third of the way down, as far as the
  photo allows. A fighter's photos are tried in that order and the first good one wins, so most need no
  download. Everything is kept in `data/photo_cache.json` and re-checked after 90 days, so a weekly run
  only asks about new names and photos. Requests are paced (one every 3 seconds) and wait when
  Wikimedia asks; after 10 refusals the run stops downloading. Champions are checked first, then the
  current roster. A photo that could not be checked yet is shown only if it is at least 500 px and not
  wide (framed from the top centre) and is checked on a later run; other unchecked photos are left out
  until then. A fighter with no photo that passes these rules gets their biggest free photo of at least
  180 px that isn't very blurry (sharpness 20 or more) instead, marked `small` in the data: the cards are
  small, so it still looks fine there, and a soft photo beats no photo. `data/reference/photo_overrides.csv` fixes photos by hand: `fighter` is the name as the
  site shows it or a ufcstats fighter ID; `commons_file` (optional) is a freely licensed file on Commons,
  tried first and checked like the rest; `fx`, `fy` (optional) are where the face is, in percent across
  and down, for the rare photo the check gets wrong (a large skin-toned background such as gold
  curtains); `note` says why. The page loads Wikimedia's standard thumbnail
  sizes (500 to 1920 px) and lets the browser pick the smallest sharp one; if a size is refused it falls
  back to 500 px, then to the figure. Most current fighters have no free photo (their pictures belong to
  the UFC or to photographers, and free-looking uploads of them were deleted from Commons as copies),
  so a fighter with no free photo at all gets **ESPN's headshot** instead, if Wikidata lists their ESPN
  fighter ID (property P10073; nothing is collected from ESPN's site). The page loads it straight from
  ESPN, nothing is copied into this project, and it is credited "Photo: ESPN". These are ESPN's
  copyrighted photos, not free ones: the project owner chose to show them, and they come out if ESPN or
  the UFC asks. Everyone else shows a figure in their stance (mirrored for southpaws) with their
  initials. In each letter of the A-Z list, fighters with a photo come first.
- **Search** looks at every fighter (name and nickname, ignoring accents) and allows a typo or two per
  word, so "Islam Makachev" finds Islam Makhachev.

## How the model works

*For readers who don't do statistics.*

**What it predicts.** For each bout on the next card: the chance that each fighter wins, and how
(KO/TKO, submission or decision). It's a chance, not a pick: 60% means that in many fights like
this one, the favourite should lose about 4 in 10.

**What it knows.** Every UFC bout and fighter from ufcstats.com since 1994, round by round, plus
the results (not the detailed stats) of any newer events from Wikipedia while ufcstats is behind.
For each bout it only ever uses what was known *before* fight night: a fight never sees its own
result or anything that happened later. Automated tests check this.

**Step 1: a rating.** Every fighter starts at 1500 Elo points (the chess rating system). After
each bout the winner takes points from the loser: more for beating someone highly rated, more for
a finish, more in a fighter's first few bouts while we're still learning about them.

**Step 2: sixty comparisons.** For each bout we line the two fighters up on 60 measures: rating,
age, reach, record, striking and takedown numbers over their whole UFC career and their last few
fights, and so on. For each one we take red minus blue.

**Step 3: weights.** The model learned from the 2005–2022 bouts how much each difference tends to
matter. Each difference times its weight gives a push towards one fighter. The pushes add up to a
score, and an S-shaped curve turns the score into a chance between 0% and 100%. The dashboard's
"walk through one prediction" shows these pushes for every bout, grouped into 15 plain-English
groups (age, rating and record, striking defense, ...), and they add up exactly to the shown chance.

**Step 4: honest checking.** The model's settings were chosen using bouts up to 2023 only. Then it
was tested on the 1,539 bouts from January 2024 to November 2026, which it had never seen (numbers
from the 9 December 2026 run; the weekly refresh adds each new event to this test, and the
dashboard's Track record always shows the latest):
it picked the winner 64% of the time, against 55% for the Elo rating on its own. Its chances were
close to honest, if a little too cautious with clear favourites: in the tenth of bouts where it
gave the favourite about 74%, they won 82%. The betting market was
better still (70% of winners on the bouts with odds). That's expected: bookmakers also know about
injuries, weight cuts, training camps and fighters' careers outside the UFC. Full details, with
uncertainty ranges, are in the [model card](reports/model_card.md).

**Step 5: the live test.** Those test fights had already happened when the model was built, and the
test was also used to choose between two versions, so its score is slightly flattering. The clean
check is the future: since December 2026 every prediction is saved before the fight (with its date in
the git history) and graded once the result is in. The dashboard's Track record page keeps that
running score next to the betting market's. One card is a small sample, so it means more after many
events.

**What it can't see.** A fighter's record before the UFC (so debutants are close to a coin flip for
the model), injuries, short-notice replacements, and anything else that never shows up in the
official stats.

## The dashboard data (`web/data/predictions.json`)

Written by `python -m src.export`. Every number the dashboard shows comes from this file, and every
number in this file is computed by code in `src/` from the sources above.

**How a bout is scored.** The card's bouts are added to the fight history as bouts with no result
yet, and the Step 3 feature code is rerun. Because every feature only looks at earlier bouts, the
new rows see exactly what a fight-night prediction may see, and no older row changes (a test checks
this). The production model (the chosen recipe refit on every bout to date) then gives:

- `score` = sum over the 60 features of weight × (red − blue) ÷ typical difference (no intercept, so
  swapping the corners flips the sign and the two chances always add up to 100%).
- `p_red` = 1 / (1 + e^(−score / T)), with the temperature T (1.016) fitted on 2023 bouts.
- `methods`: P(red by KO/TKO) = P(red wins) × P(KO/TKO | red wins), and so on for the six endings.
  The second factor comes from a separate model of *how* a winner wins (multinomial logistic
  regression on 23 inputs: finishing record, output, defence, durability of the opponent,
  scheduled rounds, weight class).
- `contributions`: the 60 pushes added up within 15 groups, so the rows add up exactly to `score`.
  Each row also shows one representative stat for each fighter; "(est.)" marks a value ufcstats
  doesn't list, which the model filled with a typical estimate.

**Skills (0–100)** are display-only: the model doesn't use them. Each is a percentile rank
within the fighter's weight class, among fighters with a UFC bout in the last 3 years.

| Skill | Measures |
|---|---|
| Striking | significant strikes landed per minute; significant-strike accuracy (landed ÷ attempted) |
| Power | knockdowns per 15 minutes; KO/TKO wins ÷ UFC bouts |
| Wrestling | takedowns landed per 15 minutes × takedown accuracy (landed ÷ attempted) |
| Grappling | share of fight time spent in control; submission attempts per 15 minutes |
| Defense | striking defense (1 − opponents' significant-strike accuracy); takedown defense (1 − opponents' takedown accuracy) |
| Cardio | significant strikes attempted per minute in rounds 3 and later ÷ the same in round 1 (bouts with 5-minute rounds); decision wins ÷ decisions with a winner |

- *Rank:* percentile = 100 × (rank − 0.5) ÷ number of fighters, ties sharing a rank. For a skill
  with two measures, each measure is ranked, the two ranks are averaged, and the average is ranked
  again, so 50 is always the middle of the division.
- *Small samples:* every rate is computed as (fighter's total + division rate × k) ÷ (fighter's
  denominator + k), where k is one average 15-minute fight in that division (one 5-minute round for
  the cardio rates, one bout for the KO rate, one decision for the decision win rate). So a single
  good night can't put anyone at 100.
- *Weight class:* a card fighter is ranked in the class of this bout (for a catchweight bout, their
  usual class); everyone else in the class of their latest bout at a standard weight.
- A fighter making their UFC debut has no UFC stats, so `skills` and `tape` are empty (`null`).

**Tale of the tape** (`tape`): plain UFC career numbers, not shrunk or ranked. Strikes landed per
minute, striking accuracy, takedowns per 15 minutes, takedown defense, submission attempts per
15 minutes, and finish rate = (KO/TKO + submission wins) ÷ UFC wins. `record` counts UFC bouts only.

**Also in the file:** `elo` and `elo_history` (the last six ratings, from
[Elo](reports/elo_report.md)); `odds` (the consensus prices, plus the chance after removing the
bookmakers' margin: each implied chance divided by their sum); `rankings` (top 10 by Elo in each
division); `track_record` (the Step 5 test: summary, by year, calibration and the latest events,
from the copy of the model frozen at the end of 2022); `upcoming_events`; `sources`; and in `model`,
the weights, the groups, the test scores and both training windows (`trained_from`–`trained_through`
for the copy making the predictions, `tested_copy_trained` for the copy the backtest scored).
`data_status` says how current the history is (detailed stats through, results through, which
events came from Wikipedia, which completed events are missing), which the dashboard shows as a
notice. `live_record` is the live grading below. Missing numbers are written as `null`, never `NaN`,
which browsers can't read.

**Prediction log.** Every export also appends the card's predictions to `data/prediction_log.csv`
(one row per bout per day), so each prediction is on record before the fight, and the weekly commit
puts its date in the git history.

**Live record (`src/live.py`).** Every export grades the log: for each bout, the *last* prediction
saved before fight day (a prediction saved on fight day itself is never graded) is checked against
the result, found by date and fighter IDs (a fighter whose temporary debut ID was later replaced by a
ufcstats ID is matched by name). Only bouts with a winner are graded; draws, no contests and
cancelled bouts are listed. It reports picks right, log loss and Brier score, and the betting market
on the same bouts. Unlike the backtest, these bouts happened after the model was built, so this is
the clean test going forward. Details per bout: [reports/live_record.md](reports/live_record.md).

## The dashboard

`web/index.html` is one file: the page, its styles and its code. It is styled like a fight-night
broadcast graphic: a graphite background, the red corner always on the left and the blue corner always
on the right, split bars that grow out from the middle, square corners, and one typeface (Archivo) used
at several widths, narrow for names and numbers. Gold marks state only (the model's lean, the selected
bout, champions). The design notes are in [PRODUCT.md](PRODUCT.md) and [DESIGN.md](DESIGN.md). On load it `fetch()`es
`data/predictions.json` and builds every view from it. Nothing about fighters, ratings, weights or
odds is written in the page itself, and a test checks that every field the page reads is one the
export writes. While the file loads, the page shows a loading card; if the file is missing or broken
it shows what went wrong and how to make it (`python -m src.export`).

| View | What it shows, and where it comes from |
|---|---|
| Predictions | Win % (`p_red`), method of victory (`methods`), skill radar (`skills`), model vs market (`odds`), tale of the tape (`tape`) for the chosen bout |
| Overview / Fight card | Every bout on the card with the model's pick, records, nicknames and the consensus odds. **Your pick**: choose a winner for each bout yourself; picks are saved in your browser only and lock about 4 hours before the main card (when the first prelim starts) |
| Fighters | A character-select roster: the current champions as tall slanted panels with their names above, opening on hover, then every fighter A to Z (current roster or all-time, by division), with search; click any fighter for their sheet of UFC numbers. Fighters on this week's card link to their full skills profile. **Match up vs…** puts any two fighters side by side (a fantasy matchup): their numbers, with a dot on the better one, and a win chance from the two Elo ratings alone (`expected()` in `src/elo.py`; the page says how often that formula picked the winner in the backtest, 56%, against the full model's 64%). **Copy link** shares a fighter (`#fighter/ID`) or a matchup (`#vs/ID/ID`) |
| Betting | Each fighter's odds (the median across the sportsbooks in `odds`), favorite or underdog, the chance the price needs to break even (bookmaker's cut included), the bookmakers' no-margin chance and the model's chance (`p_red`) side by side, and the model's **lean**: the side where the model's chance is higher than the price needs, by how many points (slight under 5, lean 5 to 10, strong 10 or more). Sort by card order or biggest lean; American or decimal odds. A lean is not a tip: the page says next to it that on the 996 past bouts with odds the market picked the winner more often than the model (`track_record.with_odds`), that it is analysis only, and that betting is for adults only. Tested in `tests/test_dashboard_betting.py` |
| Market | Model vs the bookmakers' no-margin chance for each bout; type other odds to recompute |
| Model lab | The walk-through (`contributions`, which add up to `score`; ÷ T gives the win %), the S-curve, how far each group of stats moves a typical prediction, and the Elo rankings for the card or any division |
| Track record | The live record (saved predictions graded after each card, against the betting market), **You vs the model** (your picks from the Fight card, scored on the same graded bouts as the model's), then the Step 5 backtest: accuracy, log loss, year by year, calibration chart, and pick-by-pick results for the latest events |

Things worth knowing:

- The sidebar counts down to the start time when one is entered in `data/reference/event_times.csv`
  (shown in the visitor's own time zone), and otherwise only counts the days to fight day, never a
  made-up hour. The LIVE card only appears as a preview (Preferences → Preview live event).
- **Add to calendar** (sidebar and Fight card) makes an `.ics` file in the browser for the next event:
  the main card's start time and 3 hours when a start time is entered, otherwise an all-day event on
  fight day.
- The number next to "Fight card" is the bouts still to be fought: all of them until fight night;
  then, from 5 hours before the start (12 hours before fight day if no start time is entered), the
  visitor's browser reads the event's Wikipedia page every 3 minutes while the page is open and counts
  the bouts with no result yet (`web/card_progress.js`, tested in `tests/test_card_progress.py`). It
  is only as quick as Wikipedia's editors, usually a few minutes, and disappears when the card is over.
- Debutants have no UFC stats: their radar, skills and tape show "UFC debut: no stats yet" / "—".
- Odds appear only next to "Analysis only, not betting advice."

| | |
|---|---|
| ![Predictions](docs/screenshots/1-predictions.png) | ![Model lab](docs/screenshots/6-model-lab.png) |
| ![Fight card](docs/screenshots/3-card.png) | ![Track record](docs/screenshots/7-track-record.png) |
| ![Betting](docs/screenshots/8-betting.png) | ![Fighters](docs/screenshots/4-fighters.png) |

More in [docs/screenshots](docs/screenshots). They show the UFC 335 card as exported on 11 December 2026.

## Weekly refresh

[`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) runs on GitHub's servers every
Wednesday at 15:00 UTC (9 AM US Central), after the weekend's results and before the next Saturday
card. It can also be started by hand from the repository's **Actions** tab (**Weekly refresh → Run
workflow**, with a box to tick for retraining). There is no server to look after and nothing runs on
anyone's PC.

Each run:

1. pulls the latest ufcstats CSVs (`src.ingest --refresh`);
2. rebuilds the tables, adds backup results from Wikipedia for events newer than the ufcstats data,
   and rebuilds the Elo ratings and features (`src.clean`, `src.backfill`, `src.elo`, `src.features`,
   `src.odds`);
3. retrains the model (`src.train`) on the first scheduled run of each month, when asked to, or
   if no saved model exists; every other week it re-scores with the saved model in `models/`;
4. reruns the honest test (`src.evaluate`), so the track record includes every new event;
5. fetches the next card and current odds, scores it, and grades every saved prediction whose fight
   now has a result (`src.export --refresh`, which runs `src.live`), then rebuilds the Fighters page
   data (`src.roster`);
6. runs the tests (`pytest`): if anything fails, nothing is committed or published and the site
   keeps the last good version;
7. commits the new `web/data/predictions.json`, `web/data/fighters.json`, `data/prediction_log.csv`,
   `data/photo_cache.json`, `reports/` and `models/`,
   so every published prediction is in the git history with a date;
8. publishes `web/` to GitHub Pages.

Each run fetches about ten pages in total: the CSVs and the odds file from GitHub (the odds file at most
once a month), a few Wikipedia pages (the events list, the next card, one page per event the
ufcstats data is missing, the current-roster page, and photo lookups for newly listed fighters only)
and one BestFightOdds page. If BestFightOdds is down or refuses the
request, the card is still scored and the page shows "odds unavailable this update". Each run's
summary (event, backup and missing events, odds, live record) is on its page in the Actions tab.

Before going live, a clean copy holding only the committed files ran the weekly steps in 45 seconds
and produced exactly the same predictions as the development machine; the monthly retrain path
(about 35 seconds more) reproduced the same model. The first run on GitHub (10 December 2026,
started by hand with retraining) passed every step in about 3 minutes and published in 9 seconds.
It gave the same chances for every bout, and its test metrics matched to 13 decimal places (only
the charts' pixels differ, because Linux draws fonts differently).

GitHub pauses scheduled workflows in a repository with no activity for 60 days and emails the owner;
the weekly commits should count as activity, and if it is ever paused, one click on the Actions tab
turns it back on.
