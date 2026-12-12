"""The dashboard's Betting page (web/index.html, V.betting).

It shows each fighter's odds, the chance the price needs to break even, the model's chance, and the
side where the model's chance is higher than the price needs (a "lean"). These tests keep the
framing honest (analysis only, adults only, the market's better record shown) and check the
break-even maths against the same formula written in Python. The maths tests run the page's own
JavaScript with Node.js and are skipped if Node is missing.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"
PAGE = (WEB / "index.html").read_text(encoding="utf-8")
JS = PAGE[PAGE.index("<script>"):PAGE.rindex("</script>")]
NODE = shutil.which("node")


def betting_view() -> str:
    start = JS.index("V.betting=")
    return JS[start:JS.index("\n\n", start)]  # the view ends at the first blank line


def implied(odds: float) -> float:
    """Chance an American price needs to break even, bookmaker's cut included."""
    return -odds / (-odds + 100) if odds < 0 else 100 / (odds + 100)


def test_betting_is_in_the_sidebar():
    assert '["betting","Betting"]' in JS


def test_betting_page_says_analysis_only_and_adults_only():
    view = betting_view()
    assert "Analysis only, not betting advice." in view
    assert "21+" in view
    assert "isn't a tip" in view


def test_betting_page_reads_the_market_record_from_the_data():
    """The 'market beat the model' line uses the exported track record, never a typed-in number."""
    view = betting_view()
    assert "T.with_odds.market" in view and "T.with_odds.dashboard" in view
    for typed in ["69.7", "65.0", "996"]:
        assert typed not in view, typed


def node_eval(expr: str):
    """Evaluate an expression after loading the page's imp/fair/leanWord definitions."""
    defs = []
    for name in ["imp", "fair", "leanWord"]:
        m = re.search(rf"^const {name}=.*?;$", JS, re.M)
        assert m, name
        defs.append(m.group(0))
    code = "\n".join(defs) + f"\nconsole.log(JSON.stringify({expr}));"
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_break_even_matches_the_python_formula():
    for odds in [-1400, -345, -155, -110, 100, 123, 265, 750]:
        assert node_eval(f"imp({odds})") == pytest.approx(implied(odds))


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_fair_chance_removes_the_bookmakers_cut():
    red, blue, margin = node_eval("fair([-155,123])")
    assert red + blue == pytest.approx(100)
    a, b = implied(-155), implied(123)
    assert red == pytest.approx(a / (a + b) * 100)
    assert margin == pytest.approx((a + b - 1) * 100)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_lean_words_follow_the_thresholds():
    assert node_eval("[leanWord(21.6),leanWord(10),leanWord(9.9),leanWord(5),leanWord(4.5),leanWord(0.1)]") == [
        "strong lean", "strong lean", "lean", "lean", "slight lean", "slight lean"]


def test_every_priced_bout_has_odds_for_both_corners():
    """The page draws one price per corner, so the export must give both or neither."""
    d = json.loads((WEB / "data" / "predictions.json").read_text(encoding="utf-8"))
    for b in d["bouts"]:
        if b.get("odds"):
            assert isinstance(b["odds"]["red"], (int, float)) and isinstance(b["odds"]["blue"], (int, float))
