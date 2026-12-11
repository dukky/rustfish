# Drift suite (fixed-node pre-queue screen) — 11 Dec 2026: KILLED as a screen

`scripts/drift_suite.py` (stdlib only). Data lives outside the repo in
`~/rustfish-data/drift-suite/` (laptop): `suite.jsonl` (1659 positions),
`suite-labels.jsonl` (Stockfish labels), `pairs-validation.json`.

## What it is
- **Positions (`build`):** 1659 from 2552 games (4 CCRL ladders, 4-7 Dec, 1760
  games; Clover 9.1 peer match, 792 games). Our-move middlegame positions (move
  >= 10, phase >= 10, not book) from the drift window of every loss (from 3 own
  moves before the opponent's eval first sits at -0.5 to the point it stays at
  <= -1.0) and of draws from won positions (both evals >= +1.5/+1.0 until the
  opponent's eval falls to +0.5); up to 3 per game. Plus 383 random controls
  (one per game, moves 10-45). kinds: loss 931, wondraw 345, control 383;
  80% of loss positions have >= 12 pawns, 92% queens on. Game-level split:
  dev 70% / hold 30%.
- **Reference (`label`, `fill`):** Stockfish 19, 1 thread, MultiPV 4 at 2M
  nodes (measurement only). ~5-9 s per position on the M3 (one thread, under
  load): ~3 h for the suite. `fill` scores moves outside the top 4 with
  `searchmoves` at 1M nodes; unscored moves count as worse than the 4th line.
- **Run (`run`):** fixed nodes, fresh process per position, 1 thread, Hash 64;
  the move at budget/2 and /4 is read from the same trace. 200k nodes:
  **~170 s per build** for 1659 positions on 2 desktop threads (mean depth
  13.5); 1M nodes: ~11.5 min (depth 17.2).
- **Metrics (`compare`, `validate`):** paired per position: cp loss vs the
  reference best (cap 300), win-prob loss, "ok" (within 15 cp), best-move match;
  bootstrap CI and z.

## Validation (200k nodes, 20 pairs with known SPRT results + 6 dummies)
Pairs: 13 queue/SPRT pairs (combo-small-positives-r2 +15.1 ... tree-se-margin-4
-18.5, eval-scale-div40 -16.9, g18 net +6.0, tuned-stack-1 +5.2,
coupling-history +2.6, caplmr -4.1, tt-own-constants -3.8, ...) and the 7 NNUE
ablation arms measured *at nodes=200000* vs ctlA (arm0 -47.3, arm5 +16.9,
ctlB -0.07 = seed-only control).

Results with 1279 of 1659 positions labelled (the rest were labelling at report
time; the picture did not move between 1131 and 1279 labels):
- **Spearman with SPRT Elo:** cp loss +0.37, wp loss +0.34, ok +0.22, best
  +0.28 (all); held-out split: +0.01 / -0.13 / +0.09 / +0.04.
- **Separation:** abl-arm0 (-47 Elo) reaches only z -1.4 (loss) / -2.3 (best);
  tree-se-margin-4 (-18.5) has the wrong sign (+0.3); eval-scale-div40 (-16.9)
  z -2.2; combo +15 z +1.5. Dummy |z| reaches 1.6-2.0, and the seed control
  ctlB z +0.6..+1.5.
- **Dummies:** node jitter (194k/206k) changes the move in only 5-9 positions,
  and Hash 16/256 changes none (fixed-node search from a fresh hash is
  insensitive), so they underestimate chaos. The real noise floor is the
  seed-only ctlB pair: ~30% of moves change for 0 Elo, the same as real changes.
- **Why it fails:** the per-position sd of the paired loss delta is ~21 cp, while
  a -47 Elo change moves the mean by ~1 cp; +-5 Elo is ~0.1 cp, so z=2 would need
  ~10^5 positions. Move-choice chaos at fixed nodes swamps the effect of small
  search changes, whoever writes the labels. The outside reference fixes the old
  self-label bias (dummies no longer lose systematically), but not the precision.

**Verdict:** not a pre-queue screen (kill criterion met: it cannot separate the
clear wins/losses from the dummy/seed control). Keep it as a diagnostic only
(which drift positions a change fixes; cp loss per position class).

## Usage (diagnostic)
    python3 scripts/drift_suite.py run --suite S/suite.jsonl --engine BIN --nodes 200000 --parallel 2 --out base.jsonl
    python3 scripts/drift_suite.py fill --suite S/suite.jsonl --stockfish SF base.jsonl cand.jsonl
    python3 scripts/drift_suite.py compare --suite S/suite.jsonl [--split hold] [--kind drift] base.jsonl cand.jsonl
    python3 scripts/drift_suite.py validate --suite S/suite.jsonl --pairs S/pairs-validation.json --brief
