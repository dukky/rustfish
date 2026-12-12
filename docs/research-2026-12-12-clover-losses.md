# Where we lose to Clover 9.1 at equal nodes (12 Dec 2026)

Question: in which positions, and through which mechanism, does Rustduck give
away points to Clover 9.1 at 200k nodes, so that search work aims at the
actual loss. Clover is a black box (moves at a node budget only). Stockfish 19
(official release, fixed nodes) is the neutral measuring stick only.

Evidence strength: one match per engine version, one reference engine, and the
ablations are one fixed-node search per position. These are screens and
hypotheses, not verdicts.

## Data

| run | commit | games | result vs Clover | used |
|---|---|---|---|---|
| 48963834648 (12 Dec) | 4694f84 (main: H1536 + stacks 3a/3b) | 792 | **-45.9 [-60.3, -31.6]** (W164 D360 L268) | primary: games played by the binary we probe |
| 48784918531 (11 Dec) | 9ac13a5 | 792 | -94.8 [-110.5, -79.6] | cross-check |

Both runs: fastchess, nodes=200000, Hash 16, the UHO_Lichess_4852 book (each
game starts at move 8 with one side clearly better).

## Method (scripts in `scripts/losses/`)

1. `extract.py`: replay the PGNs (stdlib board, `board.py`), keeping losses and draws.
2. `scan.py`: Stockfish 19 at 250k nodes on every position, with the game's
   move history so repetitions count. Expected score E = (W + D/2) from SF's
   WDL output, from our side. A loss stops being scanned once E < 0.05 for 3
   positions. A draw is scanned only if both engines' printed evals showed us
   >= +0.8 at some point, and stops after 16 positions at a dead draw.
   "Draws from better" = draws where E reached >= 0.7.
3. `mistakes.py`: every move whose swing at 250k nodes is >= 0.07 is
   re-scored at 1M nodes (both positions). A **mistake** = the mover loses
   >= 0.10 E at 1M. Positions with a halfmove clock of 100+ are pinned to
   E = 0.5, because the reference searches on past the 50-move draw.
   **Decisive mistake** = our first mistake in the game.
4. `probe.py`, per decisive position, all searches fresh with game history,
   1 thread, Hash 16:
   - ours (main 4694f84, bench 177031) at 200k / 1M / 4M nodes, keeping the
     iteration trace;
   - ours searching the line after the game move and after SF's move, at
     200k and 1M nodes;
   - Clover at 200k / 1M / 4M nodes;
   - SF at 1M nodes scoring every candidate move.
   An engine "avoids" the mistake if its move loses < 0.10 against the
   reference.
5. `ablate.py` + `arms.json`: on the 210 decisive positions where ours@200k
   still plays a bad move (classes B, D, E, F below), one 200k search per
   arm with a `--features tune` build (bench 177031, identical). The arms
   weaken one mechanism at a time, plus a dummy (AspirationWindow 31) and a
   2x-nodes arm.
6. `analyze.py`: tables. Weight = E lost; bootstrap CIs over games for
   shares, Wilson CIs for counts.

`decisive-2026-12-12.epd`: all 417 decisive positions of the 12 Dec run,
sorted by E lost:
- `bm` = SF's move, `am` = our game move (SAN);
- `c4` = the game move in UCI, so it works with `scripts/diag/epd_depth.py`;
- `c0` = loss, phase, nature and class;
- `c1` = the full FEN.

Note that EPD drops the game history.

## 1. Game-level accounting (12 Dec)

| set | games | with >= 1 mistake of ours | our big mistakes (sum E) | our small drops (< 0.10 each) | Clover mistakes (E gained back) |
|---|---|---|---|---|---|
| losses | 268 | 238 (89%) | 109.6 | 66.2 | 51.0 |
| draws from better | 203 | 179 (88%) | 94.1 | 70.9 | 62.0 |

- 30 losses have no single mistake of 0.10 or more. 26 of them start book-lost (E < 0.3).
- **Losses and failed conversions weigh about the same.** 44% of the E lost in
  decisive mistakes comes from draws we failed to convert, 56% from losses.
- About 40% of what we give away is small drift: many drops under 0.10 each.
- The decisive mistake comes early: median ply 11 after the book, so around
  move 13. Phase: opening/early middlegame (non-pawn material >= 46) 84% of
  count and 80% of E lost; middlegame 16%; endgame 4%.

## 2. Category table (417 decisive mistakes, 82.0 E lost)

| class | n | share of E lost [95% boot] | reading |
|---|---|---|---|
| A. ours@200k fresh avoids it (game state: TT/history noise) | 124 | **30%** [26, 35] | a coin flip: the same binary plays a good move when started fresh |
| B. both miss at 200k, Clover fixes by 4M | 108 | **26%** [21, 30] | hard for both at this budget; not a per-node gap |
| C. both miss, Clover still wrong at 4M | 83 | **19%** [15, 23] | hard positions (or SF disagreement) |
| D. Clover@200k avoids, ours fixes at 1M (5x) | 57 | **14%** [10, 17] | per-node gap |
| E. Clover@200k avoids, ours only at 4M (20x) | 18 | 5% [2, 7] | per-node gap, deep |
| F. Clover@200k avoids, ours wrong even at 4M | 27 | 6% [4, 8] | blind: eval or structure |

**Per-node gap (D+E+F): 25% of the E lost (n=102).** The 11 Dec run on the
older binary gives the same picture: A 43%, B 23%, C 11%, D+E+F 23%.

Nature of the mistake (from SF's lines; "tactical" = a material swing of 2+
within 10 plies, or mate):

| nature | share of E lost |
|---|---|
| positional (no material swing in the reference line) | **86%** [82, 90] |
| forcing tactic against us | 6% |
| missed winning shot / quiet win of material | 6% |
| quiet-move tactic against us | 2% |

Inside the per-node gap set, tactical cases are 7/102 (7% [3, 13]).

Other flags, each with a 95% CI:
- our move was a capture 10% [7, 13];
- we allowed a dead draw 1%;
- halfmove clock >= 50: 0%;
- passed-pawn races: 0%;
- our king zone attacked on 4+ squares: 7%;
- our printed eval was >= 100 cp above SF's after the move: 9% [6, 12]. The
  median overestimate is +37 cp: we are mildly optimistic, not blind.

How often each engine avoids the decisive mistake when started fresh:

| budget | 200k | 1M | 4M |
|---|---|---|---|
| Clover | 48% | 63% | 71% |
| ours | 30% | 53% | 64% |

So ours at 1M is about Clover at 200k, a 5x node gap. That is consistent with
the node map's "constant ~2x tree, 3 plies shallower".

Gap cases (n=102):
- **Our engine prefers SF's move when it searches that line directly: 52% at
  200k, 80% at 1M.** In half the gap cases our search can see the better
  move. The root search did not give it enough effort before the budget ran
  out: the alternative stays a reduced, late, quiet move until a deeper
  iteration.
- Nodes to settle on a good move: ours/Clover median 10x (p25 1.9x, p75 41x).
- Settling depth: ours median 16, Clover median 13.

## 3. Ablations at equal nodes (210 positions where ours@200k fails)

| arm | fixed | vs dummy (paired gains/losses) | z |
|---|---|---|---|
| dummy AspirationWindow 31 (noise floor) | 54 (26%) | - | - |
| nodes 2x (400k) | 59 (28%) | +32 / -27 | 0.7 |
| futility weak (max depth 3, margins 500/700) | **72 (34%)** | +40 / -22 | **2.3** |
| LMP off (limits 24/32/40) | 67 (32%) | +30 / -17 | 1.9 |
| LMR only from move 8 | 66 (31%) | +33 / -21 | 1.6 |
| NMP strict | 60 (29%) | +31 / -25 | 0.8 |
| SE off, RFP off, razor off, SEE prune weak, LMR light, wide aspiration | 55-59 (26-28%) | | 0.1-0.7 |
| ProbCut weak | 49 (23%) | +23 / -28 | -0.7 |

Key reading:
- **Any perturbation flips about a quarter of these mistakes.** The 1-cp
  aspiration change fixes 26%, and doubling the nodes fixes only 28%. 163 of
  the 210 are fixed by at least one arm. The decisive mistakes are mostly
  near-ties at the root where our 200k tree lands on the wrong side, not
  positions that one pruning rule systematically hides.
- No arm is significant after correcting for 12 comparisons (|z| > 2.9).
- The three arms with the largest effect all keep more **late quiet moves at
  low depth**: futility, LMP and late-move LMR. That is a consistent
  direction at hypothesis level. The deep-tree arms (SE, ProbCut, NMP, RFP)
  sit at the noise floor.

## 4. What this says next to the node map

- The node map (11 Dec) found the excess tree at the frontier: 71% of nodes
  at depth <= 2 plus qsearch, and a constant ~2x overhead set by depth 8.
  This study agrees from the game side:
  - our losses are quiet, early-middlegame choices between near-equal moves;
  - Clover settles on the better move about 3 plies earlier (10x fewer nodes, median);
  - our own line-search sees the better move half the time at 200k.
- What doubling the budget buys is about the same as noise. So the per-node
  gap is not one pruning bug; it is general frontier efficiency.
- Tactics, endgames, horizon effects, 50-move and repetition handling and
  pawn races are **not** where the points go: about 14% tactical, 4% endgame,
  0-1% for the rest.
- 30% of the E lost (class A) are mistakes that main does not repeat when
  started fresh. They are not worth search work by themselves; they mark how
  many positions sit on a knife edge, where any gain in per-node quality pays.
- 45% (B + C) are positions where Clover at 200k also errs. Only better
  evaluation or much more depth would fix them. That favours net and eval
  work over search for nearly half the losses.

## 5. Implicated mechanisms and testable changes (ranked)

**1. Low-depth quiet-move pruning: futility, LMP and late-move LMR at depth <= 3-8.**
- Evidence: the strongest ablation signals (z 2.3 / 1.9 / 1.6, same
  direction); 52% of gap cases are moves we rate better when searched
  directly.
- Example: `r1bqk2r/p3b1pp/2p3n1/2p1pp2/P7/BPN2N2/2PPQ1PP/R4RK1 w kq f6`, bm
  Qc4, am d3 (E 0.47 -> 0.01; class D).
- Change: make futility and LMP history-aware for the top-history quiets
  (exempt or raise the margin when the quiet's history is in the top decile),
  instead of loosening them globally. The node map says global loosening costs
  depth. Tunables `FutilityHistMul` and `LmpHistMul16` already exist (default
  0) and are the cheapest arms.
- Screen: `ablate.py` on the 210 positions vs the dummy (needs z > 2.9 at
  equal nodes), then a 200k-node self-play SPRT [0, 5], then STC.

**2. Root and near-root effort on the second-best move (move ordering and reductions in PV nodes).**
- Evidence: our line search prefers SF's move in 52% (200k) / 80% (1M) of gap
  cases, yet the root picks it late (median settle depth 16 vs 13).
- Example: `3rr1k1/1p1qpp2/2p1b1pB/p2n3p/P2P4/2P2QPP/1P3P1K/2R1RB2 b - -`,
  bm f6, am Nb6 (E 0.42 -> 0.01).
- Change: in PV nodes at ply <= 2, cap the LMR reduction of the 2nd-4th
  moves at 1 ply, or reduce less for moves whose score at the previous
  iteration was within a margin of the best. Use our own root move-score
  bookkeeping; no peer formula.
- Screen: the fix rate on the 102 gap positions at 200k (vs dummy) and
  nodes-to-settle with `epd_depth.py` on `decisive-2026-12-12.epd`; then a
  200k-node SPRT.

**3. Frontier cost: qsearch futility and the double-counted drop node (node map H1).**
- Evidence: ours at 1M is roughly Clover at 200k on these positions, and the
  ablations show no single deep rule matters. What remains is the general ~2x
  frontier overhead. The node map's H1 addresses exactly that.
- Change: H1a (qsearch delta pruning, `QsFutMargin`). Every node saved
  becomes depth on these near-tie decisions.
- Screen: nodemap qsearch share plus the fix rate on this EPD set at 200k;
  then STC.

**4. Eval in early-middlegame quiet positions (not search).**
- Evidence: 45% of the E lost is in positions where Clover at 200k is also
  wrong (B + C); 86% of all decisive mistakes are positional; 80% fall right
  after the book.
- Change: feed the decisive positions into the net programme as a validation
  probe: SF-better-move agreement of a new net at fixed nodes on the 417 FENs.
  Not a training set: it is tiny and comes from Clover games.
- Screen: the agreement rate per net (a cheap, deterministic number per gate).

**5. Not implicated (deprioritise for Clover-gap work):**
- SE (the 6 Dec suspect) and ProbCut, both at or below the noise floor;
- RFP, razoring and aspiration width;
- qsearch checks, 50-move and repetition handling, endgame technique.

## Caveats

- The reference is one engine at 1M nodes. Some C-class "mistakes" may be SF
  disagreements.
- Probe and ablation searches are single runs. The dummy arm shows how chaotic
  single runs are (26% flip). Any screen built on this set must use paired
  comparisons against a dummy arm, never against base alone.
- Clover's own mistake count (564 in our non-wins) is selection-biased and
  not a symmetric control.
- `go nodes` counts differ between engines (the node map found 15.6%
  double-counting on our side), so "ours at 1M = Clover at 200k" overstates
  the gap by about 1.2x.

## Reproduce

```
python3 scripts/losses/extract.py --us rustduck --run <run> work/g<tag>.jsonl games-*.pgn
SF=<stockfish> OURS=<rustduck> PEER=<clover> bash scripts/losses/pipeline.sh <tag> first   # from a dir with work/ and scripts/
python3 scripts/losses/analyze.py --first-only --mistakes work/m<tag>.jsonl --probe work/probe<tag>.jsonl --games work/s<tag>.jsonl --epd out.epd
python3 scripts/losses/ablate.py run --ours <tune build> --ref <stockfish> --arms scripts/losses/arms.json --mistakes ... --probe ... --keys keys.txt work/abl
python3 scripts/losses/ablate.py report --arms scripts/losses/arms.json --mistakes ... --probe ... --keys keys.txt work/abl
```

Run time on the desktop at 3 threads: about 1.5 h per run for scan + refine,
about 30 min for the decisive-position probes, about 10 min for the ablation.

Rename note: the 12 Dec peer-match PGN names our engine `rustduck` (11 Dec:
`rustfish`), and `peer-result.json` still uses the key `rustfish_sha`.
