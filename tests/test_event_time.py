"""The optional start time in data/reference/event_times.csv (the countdown's target)."""
import datetime as dt

import pytest

from src.export import event_start, parse_start

HEADER = "event_date,start_time,time_zone,what,source\n"


@pytest.mark.parametrize("date,time,zone,utc", [
    ("2026-12-12", "9:00 PM", "ET", "2026-12-13 02:00"),    # winter: ET = UTC-5, so it is Sunday in UTC
    ("2026-07-11", "9:00 PM", "ET", "2026-07-12 01:00"),    # summer: daylight saving, ET = UTC-4
    ("2026-12-12", "21:00", "et", "2026-12-13 02:00"),      # 24-hour clock, any case
    ("2026-12-12", "6 pm", "PT", "2026-12-13 02:00"),       # the same moment in Pacific time
    ("2026-12-12", "12:30 AM", "UTC", "2026-12-12 00:30"),  # 12 AM is just after midnight
    ("2026-12-12", "12:00 PM", "UTC", "2026-12-12 12:00"),  # 12 PM is noon
    ("2026-12-05", "18:00", "Asia/Riyadh", "2026-12-05 15:00"),  # any named time zone
])
def test_parse_start(date, time, zone, utc):
    assert parse_start(date, time, zone).strftime("%Y-%m-%d %H:%M") == utc
    assert parse_start(date, time, zone).tzinfo == dt.timezone.utc


@pytest.mark.parametrize("time,zone", [("25:00", "ET"), ("13 PM", "ET"), ("0 AM", "ET"), ("evening", "ET"),
                                       ("10 PM", "Mars"), ("9:75 PM", "ET")])
def test_parse_start_rejects_bad_input(time, zone):
    with pytest.raises(ValueError):
        parse_start("2026-12-12", time, zone)


def test_event_start(tmp_path):
    f = tmp_path / "event_times.csv"
    assert event_start(dt.date(2026, 12, 12), path=f) == (None, None)          # no file: no time, no problem
    f.write_text(HEADER + "2026-12-05,8:00 PM,ET,Main card,\n")
    assert event_start(dt.date(2026, 12, 12), path=f) == (None, None)          # no row for this event
    f.write_text(HEADER + "2026-12-12,10:00 PM,ET,Main card,first guess\n"
                 "2026-12-12,9:00 PM,ET,,news listings\n")                     # the last row wins
    start, problem = event_start(dt.date(2026, 12, 12), path=f)
    assert problem is None
    assert start == {"utc": "2026-12-13T02:00:00Z", "what": "Main card", "entered": "9:00 PM ET",
                     "source": "data/reference/event_times.csv (news listings)"}


def test_event_start_reports_a_bad_row(tmp_path):
    f = tmp_path / "event_times.csv"
    f.write_text(HEADER + "2026-12-12,late,ET,Main card,\n")
    start, problem = event_start(dt.date(2026, 12, 12), path=f)
    assert start is None and "can't read the time" in problem


def test_shipped_file_is_valid():
    """Every row in the repo's own file must parse, so a typo never reaches the weekly run unnoticed."""
    import pandas as pd
    from src.export import EVENT_TIMES
    for r in pd.read_csv(EVENT_TIMES, dtype=str).fillna("").itertuples():
        start, problem = event_start(dt.date.fromisoformat(r.event_date), path=EVENT_TIMES)
        assert problem is None and start is not None, r
