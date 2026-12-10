"""web/card_progress.js: the fight-night count of bouts left, read from the event's Wikipedia page.

The function runs in visitors' browsers, so these tests run it with Node.js (skipped if Node is missing).
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import backfill
from tests.test_backfill_live import RESULTS_PAGE, UNFINISHED_PAGE

JS = Path(__file__).resolve().parents[1] / "web" / "card_progress.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def progress(wikitext: str):
    code = ("const {cardProgress}=require(process.argv[1]);let s='';process.stdin.on('data',d=>s+=d);"
            "process.stdin.on('end',()=>console.log(JSON.stringify(cardProgress(s))));")
    out = subprocess.run([NODE, "-e", code, str(JS)], input=wikitext, capture_output=True, text=True,
                         encoding="utf-8", check=True)
    return json.loads(out.stdout)


def bout(red, rel, blue, method="", rnd="", time="", weight="Lightweight"):
    return f"{{{{MMAevent bout\n|{weight}\n|{red}\n|{rel}\n|{blue}\n|{method}\n|{rnd}\n|{time}\n|\n}}}}\n"


# A card during fight night: early prelims over, a draw and a no contest among them, the rest to come.
FIGHT_NIGHT = (
    "'''UFC 999''' is an upcoming event.<ref>{{Cite web|url=https://example.org|title=x}}</ref>\n\n"
    "==Background==\nA bout {{MMAevent bout|not|in|the card|section}} was mentioned here.\n\n"
    "==Fight card==\n{{MMAevent}}\n{{MMAevent card|Main card}}\n"
    + bout("[[Charles Oliveira]] (c)", "vs.", "[[Diego Lopes (fighter)|Diego Lopes]]")
    + bout("[[Alex Pereira]]", "vs.", "[[Sergei Pavlovich]]")
    + "{{MMAevent card|Preliminary card|header=no}}\n"
    + bout("[[Kyler Phillips]]", "def.", "Ethyn Ewing", "{{nowrap|Submission (rear-naked choke)}}", "2", "3:12")
    + "<!-- {{MMAevent bout|Commented|out|vs.|bout|||}} -->\n"
    + bout("Fighter One", "vs.", "Fighter Two", "Draw (majority) (29–28, 28–28, 28–28)", "3", "5:00")
    + "{{MMAevent bout|Flyweight|Fighter Three|vs.|Fighter Four|No Contest (eye poke)|1|0:31|}}\n"
    + bout("Fighter Five", "vs.", "TBA")
    + "{{MMAevent end}}\n\n==Announced bouts==\n"
    + bout("Later Fighter", "vs.", "Another Fighter")
)


def test_counts_bouts_left_during_the_event():
    # 5 announced bouts on the card (the TBA one, the commented-out one and the bouts outside the
    # section don't count); 3 have a result: a win, a draw and a no contest.
    assert progress(FIGHT_NIGHT) == {"total": 5, "done": 3, "left": 2}


def test_before_and_after_the_event():
    before = FIGHT_NIGHT.replace("def.", "vs.").replace("{{nowrap|Submission (rear-naked choke)}}", "")
    before = before.replace("Draw (majority) (29–28, 28–28, 28–28)", "").replace("No Contest (eye poke)", "")
    assert progress(before) == {"total": 5, "done": 0, "left": 5}
    # the finished event page, renamed to "Results": the same pages src/backfill.py reads
    assert progress(RESULTS_PAGE) == {"total": 4, "done": 4, "left": 0}
    assert len(backfill.parse_results(RESULTS_PAGE)) == 4


def test_agrees_with_the_python_parser_on_an_unfinished_page():
    p = progress(UNFINISHED_PAGE)
    bouts = backfill.parse_results(UNFINISHED_PAGE)
    assert p["total"] == len(bouts)
    assert p["done"] == sum(b["result"] is not None or b["method_raw"] != "" for b in bouts)
    assert p["left"] > 0 and not backfill.complete(bouts)


def test_a_page_cut_off_mid_edit_counts_what_it_can():
    cut = FIGHT_NIGHT[:FIGHT_NIGHT.index("Fighter Three") - 20]   # inside an unclosed template
    assert progress(cut) == {"total": 4, "done": 2, "left": 2}


@pytest.mark.parametrize("page", ["", "No card here.", "==Fight card==\nTo be announced.\n"])
def test_no_card_means_no_count(page):
    assert progress(page) is None      # the dashboard then keeps showing the number of bouts on the card
