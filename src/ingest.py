"""Step 1a: get the raw CSVs and load them untouched.

Usage:
    python -m src.ingest            # use data/raw/ufc_data if present, else download
    python -m src.ingest --refresh  # re-download the latest CSVs from GitHub

The data comes from Greco1899/scrape_ufc_stats (GPL-3.0), which scrapes
ufcstats.com. We download the six CSV files from the repo's raw URLs; we do
not re-scrape ufcstats.com here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import pandas as pd
import requests

from .config import GITHUB_RAW_BASE, RAW_FILES, RAW_UFC, USER_AGENT


def download(force: bool = False) -> None:
    """Fetch the six CSVs from GitHub into data/raw/ufc_data (skips if present)."""
    RAW_UFC.mkdir(parents=True, exist_ok=True)
    have_all = all((RAW_UFC / f).exists() for f in RAW_FILES)
    if have_all and not force:
        print(f"Raw files already in {RAW_UFC} (use --refresh to re-download).")
        return
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for name in RAW_FILES:
        url = f"{GITHUB_RAW_BASE}/{name}"
        print(f"Downloading {url}")
        r = session.get(url, timeout=60)
        r.raise_for_status()
        (RAW_UFC / name).write_bytes(r.content)
    meta = {"source": GITHUB_RAW_BASE, "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    (RAW_UFC / "_download.json").write_text(json.dumps(meta, indent=2))


def load_raw() -> dict[str, pd.DataFrame]:
    """Load every raw CSV as text (no type guessing), keyed by short name.

    Everything is read as strings on purpose: parsing happens in clean.py,
    where each conversion is explicit and tested.
    """
    if not all((RAW_UFC / f).exists() for f in RAW_FILES):
        download()
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(RAW_UFC / name, dtype=str, keep_default_na=False, na_values=[""])
    return {
        "events": read("ufc_event_details.csv"),
        "fight_details": read("ufc_fight_details.csv"),
        "results": read("ufc_fight_results.csv"),
        "stats": read("ufc_fight_stats.csv"),
        "fighters": read("ufc_fighter_details.csv"),
        "tott": read("ufc_fighter_tott.csv"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download the CSVs from GitHub")
    args = ap.parse_args()
    download(force=args.refresh)
    for k, v in load_raw().items():
        print(f"{k:14s} {v.shape}")
