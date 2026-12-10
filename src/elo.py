"""Step 2: Elo ratings.

Usage:  python -m src.elo

How Elo works, in one paragraph: every fighter starts at 1500 points. Before
a fight, the gap between two ratings gives each fighter an expected score
(a 400-point gap means the favourite is expected to win about 91% of the
time). After the fight, each rating moves by K x (actual - expected): a win
scores 1, a loss 0, a draw 0.5. Beating someone you were expected to beat
earns a few points; an upset earns many. K controls how fast ratings react.

We try two refinements on top of a plain K:
  * finish bonus: KOs and submissions move ratings more than decisions,
    because a finish is stronger evidence of who is better;
  * new-fighter K: a fighter's first few UFC bouts move their rating faster,
    because we know little about them yet (so experienced fighters move slower).

K and the refinements are tuned ONLY on training-period fights (2005-2022),
by log loss. 2023 is used as a check; 2024+ (the test period) is never looked at.

Writes to data/processed/:
    elo_bouts.parquet    one row per bout: both fighters' ratings before and after
    elo_history.parquet  one row per fighter per bout (long format)
    elo_current.parquet  each fighter's latest rating and last-6 history
    elo_params.json      the chosen settings
and reports/elo_tuning.csv, reports/elo_report.md.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import PROCESSED, REPORTS, TEST_START, TUNE_START, VALID_START


@dataclass(frozen=True)
class EloParams:
    k: float = 32.0             # base K-factor
    finish_bonus: float = 0.0   # extra fraction of K when the bout ends by KO/TKO or submission
    new_mult: float = 1.0       # K multiplier for fighters with fewer than `new_fights` prior UFC bouts
    new_fights: int = 5
    initial: float = 1500.0     # everyone's starting rating

    def complexity(self) -> int:
        """How many refinements beyond a plain K this setting uses."""
        return int(self.finish_bonus > 0) + int(self.new_mult != 1.0)


def expected(r_a: float, r_b: float) -> float:
    """Probability-like expected score of A against B."""
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))


def k_factor(p: EloParams, n_prior: int, finish: bool) -> float:
    """K for one fighter in one bout."""
    k = p.k * (p.new_mult if n_prior < p.new_fights else 1.0)
    return k * (1.0 + p.finish_bonus) if finish else k


def update(r_a: float, r_b: float, score_a: float, k_a: float, k_b: float) -> tuple[float, float]:
    """New ratings after A scores `score_a` (1 win, 0.5 draw, 0 loss) against B."""
    e_a = expected(r_a, r_b)
    return r_a + k_a * (score_a - e_a), r_b + k_b * ((1.0 - score_a) - (1.0 - e_a))


RESULT_SCORE = {"red": 1.0, "blue": 0.0, "draw": 0.5}   # no contests ('nc') change nothing
FINISHES = {"KO/TKO", "Submission"}


def replay(fights: pd.DataFrame, p: EloParams) -> pd.DataFrame:
    """Replay bouts in the order they happened and record every rating.

    Order = event date, then the bout's position on the card (so in the
    one-night tournaments of the 1990s, a fighter's semi-final updates his
    rating before the final). A bout's *pre*-fight ratings depend only on
    bouts that came before it, which is what makes them safe to use as a feature.
    """
    f = fights.sort_values(["date", "bout_seq"], kind="stable")
    rating: dict[str, float] = {}
    count: dict[str, int] = {}
    pre_r, pre_b, post_r, post_b, n_r, n_b = ([] for _ in range(6))
    for red, blue, result, method in zip(f.red_id, f.blue_id, f.result, f.method):
        ra, rb = rating.get(red, p.initial), rating.get(blue, p.initial)
        na, nb = count.get(red, 0), count.get(blue, 0)
        s = RESULT_SCORE.get(result)
        if s is None:
            ra2, rb2 = ra, rb
        else:
            finish = result in ("red", "blue") and method in FINISHES
            ra2, rb2 = update(ra, rb, s, k_factor(p, na, finish), k_factor(p, nb, finish))
        rating[red], rating[blue] = ra2, rb2
        count[red], count[blue] = na + 1, nb + 1
        pre_r.append(ra); pre_b.append(rb); post_r.append(ra2); post_b.append(rb2)
        n_r.append(na); n_b.append(nb)
    return pd.DataFrame({
        "fight_id": f.fight_id.values, "date": f.date.values, "bout_seq": f.bout_seq.values,
        "red_id": f.red_id.values, "blue_id": f.blue_id.values, "result": f.result.values,
        "red_elo_pre": pre_r, "blue_elo_pre": pre_b, "red_elo_post": post_r, "blue_elo_post": post_b,
        "red_n_prior": n_r, "blue_n_prior": n_b,
    })


def score(bouts: pd.DataFrame, start: str, end: str) -> dict:
    """Log loss / Brier / accuracy of Elo's own win probability on bouts in [start, end)."""
    m = bouts.result.isin(["red", "blue"]) & (bouts.date >= start) & (bouts.date < end)
    b = bouts[m]
    p = 1.0 / (1.0 + 10.0 ** ((b.blue_elo_pre - b.red_elo_pre) / 400.0))
    p = p.clip(1e-6, 1 - 1e-6)
    y = (b.result == "red").astype(float)
    picks = np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1)).astype(float))  # coin-flip ties count half
    return {"n": int(len(b)),
            "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "brier": float(((p - y) ** 2).mean()),
            "accuracy": float(picks.mean())}


GRID = {
    "k": [16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 100, 128],
    "finish_bonus": [0.0, 0.25, 0.5, 1.0],
    "new_mult": [1.0, 1.5, 2.0, 3.0],
    "new_fights": [3, 5],
}
# Prefer the simpler setting unless the extra refinement improves training log
# loss by at least this much (smaller gaps are within noise for ~6,800 bouts).
MIN_GAIN = 0.001


def tune(fights: pd.DataFrame) -> tuple[EloParams, pd.DataFrame]:
    """Grid-search the settings on training-period bouts only (TUNE_START..VALID_START)."""
    rows = []
    for k, fb, nm, nf in itertools.product(*GRID.values()):
        if nm == 1.0 and nf != GRID["new_fights"][0]:
            continue  # new_fights has no effect when new_mult == 1
        p = EloParams(k=k, finish_bonus=fb, new_mult=nm, new_fights=nf)
        s = score(replay(fights, p), TUNE_START, VALID_START)
        rows.append({**asdict(p), "complexity": p.complexity(), **{f"train_{m}": v for m, v in s.items()}})
    grid = pd.DataFrame(rows).sort_values("train_log_loss").reset_index(drop=True)
    best = grid.train_log_loss.min()
    ok = grid[grid.train_log_loss <= best + MIN_GAIN].sort_values(["complexity", "train_log_loss"])
    c = ok.iloc[0]
    chosen = EloParams(k=float(c.k), finish_bonus=float(c.finish_bonus), new_mult=float(c.new_mult),
                       new_fights=int(c.new_fights))
    return chosen, grid


def to_long(bouts: pd.DataFrame) -> pd.DataFrame:
    """One row per fighter per bout."""
    cols = ["fight_id", "date", "bout_seq", "result"]
    red = bouts[cols].assign(fighter_id=bouts.red_id, opponent_id=bouts.blue_id, corner="red",
                             elo_pre=bouts.red_elo_pre, elo_post=bouts.red_elo_post,
                             opp_elo_pre=bouts.blue_elo_pre, n_prior=bouts.red_n_prior)
    blue = bouts[cols].assign(fighter_id=bouts.blue_id, opponent_id=bouts.red_id, corner="blue",
                              elo_pre=bouts.blue_elo_pre, elo_post=bouts.blue_elo_post,
                              opp_elo_pre=bouts.red_elo_pre, n_prior=bouts.blue_n_prior)
    return pd.concat([red, blue]).sort_values(["date", "bout_seq", "corner"]).reset_index(drop=True)


def last_n(history: list[float], n: int = 6, start: float = 1500.0) -> list[float]:
    """Last n ratings for the Form sparkline, padded at the front with the starting rating."""
    h = [start] + list(history)
    h = h[-n:]
    return [h[0]] * (n - len(h)) + h


def current_ratings(hist: pd.DataFrame, fighters: pd.DataFrame, fights: pd.DataFrame,
                    p: EloParams) -> pd.DataFrame:
    """Each fighter's rating after their latest bout, plus their last-6 history."""
    h = hist.sort_values(["date", "bout_seq"])
    g = h.groupby("fighter_id")
    cur = pd.DataFrame({
        "elo": g.elo_post.last(), "n_fights": g.size(), "last_fight": g.date.last(),
        "elo_peak": g.elo_post.max(),
        "elo_last6": g.elo_post.apply(lambda s: [round(x, 1) for x in last_n(s.tolist(), 6, p.initial)]),
    }).reset_index()
    last_div = pd.concat([fights[["date", "bout_seq", "red_id", "division"]].rename(columns={"red_id": "fighter_id"}),
                          fights[["date", "bout_seq", "blue_id", "division"]].rename(columns={"blue_id": "fighter_id"})]) \
        .sort_values(["date", "bout_seq"]).groupby("fighter_id").division.last()
    cur["last_division"] = cur.fighter_id.map(last_div)
    return cur.merge(fighters[["fighter_id", "name", "nickname"]], on="fighter_id", how="left") \
              .sort_values("elo", ascending=False).reset_index(drop=True)


def main() -> None:
    fights = pd.read_parquet(PROCESSED / "fights.parquet")
    fighters = pd.read_parquet(PROCESSED / "fighters.parquet")

    print("Tuning Elo on training-period bouts "
          f"({TUNE_START} to {VALID_START}, test period from {TEST_START} untouched)...")
    chosen, grid = tune(fights)
    REPORTS.mkdir(parents=True, exist_ok=True)
    grid.to_csv(REPORTS / "elo_tuning.csv", index=False)

    plain32 = EloParams(k=32)
    best_plain = grid[grid.complexity == 0].iloc[0]
    bouts = replay(fights, chosen)
    base_bouts = replay(fights, plain32)
    checks = {
        "chosen": {"train": score(bouts, TUNE_START, VALID_START), "valid_2023": score(bouts, VALID_START, TEST_START)},
        "plain_k32": {"train": score(base_bouts, TUNE_START, VALID_START),
                      "valid_2023": score(base_bouts, VALID_START, TEST_START)},
    }

    hist = to_long(bouts)
    cur = current_ratings(hist, fighters, fights, chosen)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    bouts.to_parquet(PROCESSED / "elo_bouts.parquet", index=False)
    hist.to_parquet(PROCESSED / "elo_history.parquet", index=False)
    cur.to_parquet(PROCESSED / "elo_current.parquet", index=False)
    (PROCESSED / "elo_params.json").write_text(json.dumps(
        {"params": asdict(chosen), "tuned_on": [TUNE_START, VALID_START], "min_gain": MIN_GAIN,
         "checks": checks}, indent=2))
    plot_tuning(grid, chosen)
    write_report(chosen, grid, best_plain, checks, cur, fights)


def plot_tuning(grid: pd.DataFrame, chosen: EloParams) -> None:
    """Training log loss vs K for: plain K / + new-fighter K / + finish bonus too."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, gridc = "#EFE7DA", "#0F372B", "#5C6B63", "#D9CFBF"
    series = [  # (label, rows, color, linestyle) - palette checked with the dataviz validator
        ("Plain K", grid[grid.complexity == 0], "#2F6DB5", "-"),
        ("+ faster K for new fighters", grid[(grid.new_mult > 1) & (grid.finish_bonus == 0)], "#E8392B", "-"),
        ("+ finish bonus as well", grid[(grid.new_mult > 1) & (grid.finish_bonus > 0)], "#00a383", "--"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
    for label, rows, color, ls in series:
        best = rows.groupby("k").train_log_loss.min()
        ax.plot(best.index, best.values, color=color, lw=2, ls=ls, marker="o", ms=4, label=label,
                solid_capstyle="round")
        ax.annotate(label, (best.index[-1], best.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=ink)
    pick = grid[(grid.k == chosen.k) & (grid.finish_bonus == chosen.finish_bonus) &
                (grid.new_mult == chosen.new_mult) & (grid.new_fights == chosen.new_fights)].iloc[0]
    ax.plot([pick.k], [pick.train_log_loss], "o", ms=11, mfc="none", mec=ink, mew=1.6)
    ax.annotate(f"chosen: K={chosen.k:g}, new fighters x{chosen.new_mult:g}\n(first {chosen.new_fights} bouts)",
                (pick.k, pick.train_log_loss), xytext=(30, 0.6875), textcoords="data",
                fontsize=8.5, color=ink, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=muted, lw=1, shrinkB=7))
    ax.set_xscale("log", base=2)
    ax.set_xticks(GRID["k"]); ax.set_xticklabels([str(k) for k in GRID["k"]])
    ax.minorticks_off()
    ax.set_xlim(14, 230)
    ax.set_xlabel("K-factor (how far one fight moves a rating)", color=ink)
    ax.set_ylabel("Log loss on 2005-2022 bouts (lower = better)", color=ink)
    ax.set_title("Tuning Elo: how fast should ratings react?", loc="left", color=ink, fontsize=12, pad=20)
    ax.text(0, 1.015, "Best setting per K. A coin flip scores 0.693. Test years (2024+) not used.",
            transform=ax.transAxes, fontsize=8.5, color=muted, va="bottom")
    ax.grid(axis="y", color=gridc, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=ink)
    fig.tight_layout()
    fig.savefig(REPORTS / "elo_tuning.png", facecolor=surface)
    plt.close(fig)


def write_report(chosen, grid, best_plain, checks, cur, fights) -> None:
    as_of = fights.date.max()
    active = cur[cur.last_fight >= as_of - pd.DateOffset(years=3)]
    top = active.head(15)
    c, b = checks["chosen"], checks["plain_k32"]
    best_any = grid.iloc[0]
    lines = [
        "# Elo report (Step 2)", "",
        "Generated by `python -m src.elo`.", "",
        "## Chosen settings",
        f"- Base K = **{chosen.k:g}**; finish bonus = **{chosen.finish_bonus:g}** "
        f"(KO/sub bouts use K x {1 + chosen.finish_bonus:g}); new-fighter multiplier = **{chosen.new_mult:g}** "
        f"for a fighter's first {chosen.new_fights} UFC bouts; everyone starts at {chosen.initial:g}.",
        f"- Tuned by grid search over {len(grid)} settings, scored by log loss on {c['train']['n']:,} bouts "
        f"from {TUNE_START[:4]} to {int(VALID_START[:4]) - 1}. Rule: take the simplest setting within "
        f"{MIN_GAIN} log loss of the best.",
        f"- Best setting overall: K={best_any.k:g}, finish bonus={best_any.finish_bonus:g}, "
        f"new-fighter x{best_any.new_mult:g} (first {int(best_any.new_fights)}) -> {best_any.train_log_loss:.4f}. "
        f"Best plain K: K={best_plain.k:g} -> {best_plain.train_log_loss:.4f}.", "",
        "![Elo tuning](elo_tuning.png)", "",
        "## How good is Elo on its own? (higher-rated fighter's win probability)",
        "| Setting | Period | Bouts | Log loss | Brier | Accuracy |", "|---|---|---|---|---|---|",
        *[f"| {name} | {per} | {s['n']:,} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.1%} |"
          for name, d in [("chosen", c), ("plain K=32", b)] for per, s in
          [("train 2005-22", d["train"]), ("valid 2023", d["valid_2023"])]],
        "", "For reference, a coin flip scores log loss 0.6931, Brier 0.25, accuracy 50%. "
        "Test-period (2024+) numbers are deliberately not computed here; they come in Step 5.", "",
        f"## Top 15 active fighters by Elo (fought since {(as_of - pd.DateOffset(years=3)):%b %Y})",
        "| # | Fighter | Elo | Peak | UFC bouts | Last division | Last 6 |", "|---|---|---|---|---|---|---|",
        *[f"| {i + 1} | {r.name} | {r.elo:.0f} | {r.elo_peak:.0f} | {r.n_fights} | {r.last_division} | "
          f"{' > '.join(f'{x:.0f}' for x in r.elo_last6)} |" for i, r in enumerate(top.itertuples())],
        "", "## Rating spread",
        f"- Active fighters: {len(active):,}; Elo median {active.elo.median():.0f}, "
        f"10th-90th percentile {active.elo.quantile(.1):.0f}-{active.elo.quantile(.9):.0f}, "
        f"max {active.elo.max():.0f}.",
    ]
    (REPORTS / "elo_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
