"""Shared paths and constants for the Octagon IQ pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_UFC = RAW / "ufc_data"            # the six Greco1899/scrape_ufc_stats CSVs
REFERENCE = DATA / "reference"        # small hand-checked / derived lookup files (committed)
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
WEB = ROOT / "web"

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main"
RAW_FILES = [
    "ufc_event_details.csv",
    "ufc_fight_details.csv",
    "ufc_fight_results.csv",
    "ufc_fight_stats.csv",
    "ufc_fighter_details.csv",
    "ufc_fighter_tott.csv",
]

# Identify ourselves politely to any site we contact. No personal details.
USER_AGENT = "OctagonIQ/0.1 (student sports-analytics project; low volume, cached)"

# Time-based splits (never random). Everything from TEST_START on is the
# untouched test period: no tuning, fitting or model choice may look at it.
TUNE_START = "2005-01-01"   # Elo is scored from here (earlier years = rating warm-up)
VALID_START = "2023-01-01"  # training = before this; validation = 2023
TEST_START = "2024-01-01"   # test = 2024 to the present

# Upper weight limit (lb) of each division, used to tell apart two different
# fighters who share a name (see clean.score_candidate).
WEIGHT_LIMITS = {
    "Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145,
    "Lightweight": 155, "Welterweight": 170, "Middleweight": 185,
    "Light Heavyweight": 205, "Heavyweight": 265,
}

# Betting odds, used only as a benchmark (analysis only, not betting advice).
# Source: Ultimate UFC Dataset by shortlikeafox / mdabbert (Apache-2.0 on GitHub, CC BY 4.0 on Kaggle).
# ufcscraper was the first choice but needs ufcstats.com (now behind a bot check) and a
# scripted Chrome browser visiting BestFightOdds page by page, so we use this instead.
ODDS_URL = "https://raw.githubusercontent.com/shortlikeafox/ultimate_ufc_dataset/master/ufc-master.csv"
RAW_ODDS = RAW / "odds"
