# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Two audiences, weighted equally (confirmed by the owner):

- UFC fans opening the site in the days before a card, and on fight night, to see who the model picks, how sure it is, how that compares with the betting odds, and how past picks turned out.
- College admissions readers judging the project: they need to see quickly that it is real, honest, and built with skill, and that every number traces back to code.

## Product Purpose

Octagon IQ predicts UFC fights. For the next card it shows each bout's win chance, likely method, the fighters' skills, the model against the betting market, and a live track record graded after every event. It also has every UFC fighter since 1993 on a character-select Fighters page. Success: a fan trusts it enough to check it before every card, and a reader leaves convinced the owner built a careful, honest system.

## Positioning

A student-built, fully open model whose every number traces back to code in the public repo, with predictions saved before each fight and graded in public afterwards, and no leakage (time-based splits only). It is analysis, not a tipster: it shows where it is weaker than the market as plainly as where it is stronger.

## Operating Context

- Static single-page site (`web/index.html`, vanilla JS, no framework) on GitHub Pages, rebuilt by a GitHub Actions run every Wednesday and every Saturday afternoon.
- Data: `web/data/predictions.json` (card, predictions, odds, track record) and `web/data/fighters.json` (every fighter).
- Used on desktop and phones, often right before or during a live event.

## Capabilities and Constraints

- Views: Overview, Fight card (with your own picks), Predictions, Fighters (character select, VS matchups, shareable links), Market, Model lab, Track record (live record, you vs the model, backtest), Preferences, and a Betting view (odds per fighter and the model's lean).
- "Analysis only, not betting advice" sits next to any odds. The model's chances never use the odds.
- Photos: free Wikimedia Commons photos, otherwise ESPN headshots (owner's choice, credited), otherwise a stance figure with initials.
- Respect each source's terms; match fighters by ID; no invented numbers.

## Brand Commitments

- Name: Octagon IQ.
- The Fighters page keeps its character-select layout: slanted champion panels with names above, then the A-Z card grid (owner: must stay).
- The cursor-following liquid blob stays (owner: must stay).
- The owner finds these looks AI-generated and wants them gone: big serif headings with one italic accent word, soft rounded glassy cards and pills everywhere, small tracked all-caps labels on everything, glow and soft gradient effects.

## Evidence on Hand

- Real model results: backtest on 1,552 bouts since 2024 (64.0% winners picked, log loss 0.639), the Elo-only formula (55.5%), and the betting market comparison, all in `predictions.json`.
- Live record starts with UFC 335 (12 Dec 2026).
- No testimonials, users, or press exist; none may be invented.

## Product Principles

1. Honest before impressive: show uncertainty and the market's edge plainly.
2. Every figure traces back to code and data in the repo.
3. Fight-night speed: the answer to "who wins and how sure" is visible at a glance.
4. Analysis, not advice: odds always carry the disclaimer.
