# Speed vs search per node: where the Clover gap comes from (12 Dec 2026)

Owner question: Rustduck is ~95 Elo behind Clover 9.1 at equal time. How
much of that is speed (NPS) and how much is search per node, and what should
the search do differently?

Clover is used as a black box only (matches, NPS, nodes-to-depth). No source
was read.

**Verdict.** The gap is about **half speed, half search per node**, and our
search does **not** scale worse with more nodes:

- equal time, 10+0.1: **-93.4 [-107.2, -80.0]**
- equal nodes, 200k: **-45.9 [-60.3, -31.6]**
- implied speed term: **-47.5 +/- 19.8**, from a 1.67x NPS ratio

Elo per doubling of nodes is the same for both engines at every budget from
50k to 1.6M (difference -4 +/- 8). So the search deficit is a constant
per-node efficiency offset, not a scaling problem: the same ~2x
nodes-to-depth at every depth that the node map found. The fix is to make the
shallow tree cheaper, not to change behaviour deep in the tree.

## Setup

- Engines: Rustduck main 4694f84 (bench 177031, H1536 net, tuned stacks 3a
  and 3b), built with `-C target-cpu=native` (AVX-512) on the desktop and as
  a NEON build on the laptop. Search is identical across the two builds
  (same bench). Clover 9.1: `~/agent-runs/search-depth/clover`.
- Match settings were the same as the CI peer match: fastchess 1.8.2,
  UHO_Lichess_4852_v1 in random order, paired openings, Hash 16, 1 thread,
  draw adjudication at move 40 (8 moves within 10 cp), resign at 600 cp after
  3 moves. Elo is pentanomial with a 95% CI (`scripts/sprt.py`).
- Where the cells ran: on the desktop at nice 10, 6 to 8 concurrent games.
  The four us-vs-us cells at 100k and 400k ran on the laptop at 6 games. A
  fixed node count makes the results immune to CPU load and machine.
- Scripts:
  - `scripts/diag/node_scaling.py` runs the cells. With `--pgn-ptnml`, it
    gives pentanomial counts from a PGN, for cells stopped early.
  - `scripts/diag/speed_search_decompose.py` produces the fit and the
    decomposition.
  - The raw cells are in `scripts/diag/speed-vs-search-cells.jsonl`.

## 1. NPS and nodes to depth (step 3)

All runs are single-thread, on the same positions (the 50 OpenBench FENs,
`scripts/peer_nps.py`), with the engine order alternated:

| where | Rustduck NPS (movetime) | Clover NPS | ratio | nodes to depth (us / Clover) | time to depth ratio |
|---|---:|---:|---:|---|---:|
| CI runner (run 48963826286) | 1.20M | 2.00M | **1.67** | d12: 3.79M / 2.25M (1.68x) | ~2.8x |
| desktop Ryzen 9600X, idle, pinned (reps 0-1) | 2.06M | 3.70M | **1.79** | d14: 9.62M / 4.91M (1.96x) | 2.7x |

Notes on the desktop numbers:
- Rep 2 is left out: another agent started 3 threads mid-run, which lowered
  the ratio to 1.62 with both engines slower.
- In depth runs (shorter searches) the ratio is 1.43.

We are ~1.7x slower per node and need ~1.7-2x more nodes per depth: ~2.8x
more time to reach the same depth.

## 2. Value of nodes (steps 1 and 2): Elo per doubling

Each cell plays an engine at r·N nodes against itself at N nodes.

| cell | games | r | Elo (95% CI) | Elo per doubling |
|---|---:|---:|---|---:|
| us 50k | 1000 | 2 | +136.6 [124.2, 149.3] | 136.6 |
| Clover 50k | 1000 | 2 | +137.8 [125.0, 150.9] | 137.8 |
| us 100k | 1000 | 1.6 | +82.8 [70.9, 95.0] | 122.1 |
| us 100k | 1000 | 2 | +125.4 [114.4, 136.6] | 125.4 |
| us 200k | 1000 | 1.8 | +91.3 [80.4, 102.4] | 107.7 |
| Clover 200k | 1000 | 1.8 | +98.4 [87.4, 109.7] | 116.0 |
| us 200k | 1000 | 2 | +105.3 [94.6, 116.1] | 105.3 |
| Clover 200k | 1000 | 2 | +115.6 [104.6, 126.8] | 115.6 |
| us 400k | 300 | 1.6 | +85.0 [66.7, 103.9] | 125.4 (+/- 27) |
| us 400k | 300 | 2 | +88.7 [68.3, 109.8] | 88.7 |
| us 800k | 240 | 2 | +85.7 [66.8, 105.0] | 85.7 |
| Clover 800k | 300 | 2 | +82.6 [63.4, 102.3] | 82.6 |

The Clover 800k cell was stopped at 300 games to save time, and its result
comes from the PGN.

Weighted fit of Elo per doubling against log2(nodes):

| engine | 75k | 150k | 300k | 600k | 1.2M | slope per node doubling |
|---|---:|---:|---:|---:|---:|---:|
| Rustduck | 134 | 121 | 108 | 95 | 82 | -13.1 +/- 4.7 |
| Clover | 139 | 126 | 113 | 99 | 86 | -13.2 +/- 5.6 |

- **Same returns from extra nodes.** The two curves have the same slope and
  differ by a constant 4 Elo per doubling, which is within noise (50k: -1;
  200k pooled: -9 +/- 11; 800k: +3 +/- 27).
- **Log-linear in nodes.** At 100k, r = 1.6 gives 122 per doubling against
  125 for r = 2. At 400k the two cells disagree (125 vs 89), but they are
  300-game cells with +/- 21-27 CIs.
- **Speed is worth a lot in self-play.** At ~300k nodes one doubling is
  ~108 Elo, so a 1.67x NPS ratio (0.74 doublings) is worth ~77-80 Elo
  against ourselves.

## 3. Decomposition (step 4)

Equal time = equal nodes + speed term. "Equal time" is the CI tc=10+0.1 run
48963826286 (792 games). "Equal nodes" is the CI 200k-node run 48963834648
(792 games). Both ran on main 4694f84, with the same book and runners.

| term | Elo | source |
|---|---|---|
| equal-time gap (10+0.1) | **-93.4 [-107.2, -80.0]** | CI peer match |
| search per node (200k each) | **-45.9 [-60.3, -31.6]** | CI peer match |
| speed (implied, cross-engine) | **-47.5 +/- 19.8** | difference of the two |
| speed (self-play value of 1.67x at ~300k) | -76 (our scaling) / -80 (Clover's) | section 2 fit |

**Reconciliation.**
- The direct cross-engine speed term (47.5) is ~0.6x the self-play value
  (77). This is the usual self-play inflation: Elo against yourself
  overstates Elo against another engine (STC gains shrinking against the
  ladder anchors showed the same).
- The 95% CIs are consistent at about 1.5 sigma.
- Working conversion: **one doubling of nodes (or of NPS) is worth ~60-65
  Elo against Clover-class opponents at STC, and ~105-110 in self-play.**

**Node counting moves ~15 Elo between the two terms.** The node map
(`docs/research-2026-12-11-nodemap.md`) found that 15.6% of our counted
nodes are counted twice (negamax drops to qsearch). So "200k nodes" is ~169k
positions for us.
- If Clover counts each position once (unknown), 0.245 doublings (~15 Elo
  against peers) move from "search" to "speed".
- The true split is then about **speed 47-63, search 30-46**.
- The equal-time total does not change.

**Share:** speed **~50-65%**, search per node **~35-50%**. "Half and half" is
the honest headline.

**Trend.** The 200k-node gap was -95 on 11 Dec (main before H1536 and stacks
3a/3b) and is -46 now. Treat this as a hypothesis: the runs had different
dates and runners, and nobody checked that the settings matched. If it
holds, the net plus the tuning closed half the equal-node gap in one day,
which fits "g18 beats Clover's static eval" (plan, 11 Dec).

**Time scaling.** The 4-5 Dec matches lost ~17-20 more Elo at 60+0.6 than
at 10+0.1. Self-play scaling does not explain that: our Elo per doubling
equals Clover's. Possible causes:
- the speed term grows with time (with a constant ~65 Elo per doubling it
  should not);
- a cross-engine effect, such as different blunder classes at depth (SF19
  analysis: big middlegame misses when slightly behind);
- noise, since the old matches were 440-640 games on an older main.

This is unresolved. The direct test is to repeat the CI tc match at 60+0.6
on the current main.

## 4. What the search should do differently

The scaling result removes one class of explanation. **Reductions,
extensions and TT behaviour at high depth are not where we lose:**
- each extra doubling buys us as much as it buys Clover;
- the node map's deep branching factor is the same (d12-16: 1.49 vs 1.45).

What remains is a **constant ~1.7-2x overhead in the shallow tree**, carried
up from depth ~8. Each halving of that overhead at equal quality is worth
~60 Elo against peers.

Where the overhead sits (node map, 1M nodes, older main):
- 71% of counted nodes are at depth <= 2 or in qsearch;
- 69% of depth-1 nodes exit at once by RFP, so the parent paid a make/unmake
  for a move it could have pruned;
- qsearch has no working delta pruning (34.7% of nodes);
- aspiration re-searches take 17%;
- no move-count pruning above depth 3;
- null move fails three times in four at expected-ALL nodes.

### Ranked changes, each with a cheap screen

Common screen, the "fixed-node pair":
- Fixed-node self-play vs main at 200k, 2000 games (1000 pairs), with the
  settings above. On 8 desktop threads this takes ~2.5 h; at 100k it takes
  ~1 h. It is load-immune.
- Plus nodes-to-depth on the 50 FENs (`peer_nps.py --movetime 0`).
- Read the result as Elo = log2(node saving) x ~108 + quality change. A pure
  10% node saving at equal quality shows as ~+15 self-play.
- Pass bar: >= +8 self-play at 200k, then the usual stcm queue item.
  Screens never accept.

1. **Parent-side pruning of late quiets at depth 1-3, plus LMP above depth
   3 with a depth-growing limit.** Expected **+8-15 self-play (+5-10 vs
   peers)**. This targets the biggest node class (depth-1/2 nodes that exist
   only to be RFP'd) and the unpruned d4-9 move loops.
   - Change: prune a late quiet when `-child_eval + margin(d) <= alpha`
     (the child's cached eval is already read for LMR); `LmpMaxDepth` 3 -> 5
     or 6, with limits fitted so that `cut_idx` mass stays above 99.5%.
   - Screen: nodemap share at depth 1-2 must fall >= 20% with the same
     best-move agreement at 1M nodes, then the fixed-node pair. Kill if
     nodes-to-depth 12 does not drop >= 10%.
2. **Qsearch delta pruning on the eval scale.** Expected **+5-10
   self-play**. The 11 Dec screen failed because SEE piece values did not
   match the net's eval scale.
   - Change: use per-piece values measured in eval units (fit them from our
     own net: mean eval drop when a piece is removed, by phase) and a
     tunable margin; skip a capture when `stand_pat + value_eval(captured)
     + margin <= alpha` (not in check, not a promotion).
   - Screen: qsearch share drops, then the fixed-node pair at 200k. Also
     check an 800k cell (600 games), because qsearch errors compound at
     depth.
3. **Aspiration: a window sized from score volatility, and a fail-high
   re-search one ply shallower.** Expected **+3-8**. Re-searches are 17% of
   nodes, at 0.31 fails per iteration.
   - Change: tunables `AspFailHighReduce` (default 0) and
     `AspVolatilityScale` (default 0).
   - Screen: the nodemap share of aspiration re-searches must halve, then
     the fixed-node pair.
4. **Null move at expected-ALL nodes: require a margin over beta, or reduce
   more.** Expected **+2-5**. NMP succeeds 15-29% at ALL nodes against
   38-57% at CUT nodes, and NMP is 14% of the work under depth-3 nodes.
   - Change: tunable `NmpAllMargin`, default 0.
   - Screen: the fixed-node pair. This one suits an SPSA stage at fixed
     nodes better than a hand sweep.
5. **Count each position once.** Worth **0 Elo by itself, but do it before
   1-4.**
   - Fixed-node SPSA, node-based time management and every fixed-node peer
     comparison are 15.6% off today.
   - Bench changes, but the search does not.
   - Screen: bench-identical search behaviour (same best moves and depths at
     fixed positions with scaled node budgets).

Deprioritised by this study: work aimed at deep-tree scaling, such as
singular-extension rate, deep LMR plateaus or reducing late captures at
d >= 6. They may still win small amounts in SPSA, but the data show no
slope deficit for them to fix.

### Speed is the other half

- Every +10% NPS is worth ~+9 against peers (~+15 self-play). That is the
  same exchange rate as item 1, and bench-identical speed work cannot lose
  quality.
- The H1536 net cost ~15% NPS. It passed its gate on eval quality, but the
  1.67x gap means speed work (FT/accumulator, eval cache, movegen) stays an
  Elo-per-hour peer of the search items, not a polish task.

## Confounds and evidence strength

- The CI tc and node runs: 792 games each, on mixed runner CPUs (EPYC
  7763/9V45/9V74, Xeon 6975P); NPS was measured on one runner. The speed
  term is a difference of two CIs (+/- 20).
- 400k and 800k cells: 240-300 games, +/- 19-27. They support "no slope
  difference" only roughly. The 50k and 200k cells (1000 games) carry the
  conclusion.
- Self-play Elo per doubling is not cross-engine Elo. The comparison of
  slopes is fair (same method for both engines), but absolute speed values
  need the ~0.6 factor from section 3.
- Node-map shares come from an older main (1498f25, before H1536 and the
  stacks 3a/3b tuning); the shares may have shifted.
- Process note: the laptop cells ran at 6 games past the owner's 12:25
  limit. The stop job was lost when the session was paused, and the cells
  finished on their own.

## Reproduce

```
python3 scripts/diag/node_scaling.py --fastchess ./fastchess --book UHO_Lichess_4852_v1.epd \
  --concurrency 8 --out cells.jsonl --logdir logs --pgn \
  --cell us-200k-x2,./rustduck,400000,./rustduck,200000,1000 \
  --cell cl-200k-x2,./clover,400000,./clover,200000,1000
python3 scripts/diag/speed_search_decompose.py --cells scripts/diag/speed-vs-search-cells.jsonl \
  --us rust --peer clover --nps-ratio 1.67 --n 300000 \
  --equal-node -45.9 --equal-node-pm 14.4 --equal-time -93.4 --equal-time-pm 13.6
python3 scripts/peer_nps.py --engine rustduck=./rustduck --engine clover=./clover \
  --option Hash=16 --depth 14 --movetime 1000 --repeats 3
```
