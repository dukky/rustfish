# Node map: where rustfish's nodes go (11 Dec 2026)

Step 1 of the selectivity overhaul built around eval uncertainty (plan.md,
breakthrough track). Question: where is the excess tree, so the overhaul
aims at the waste and not at depth labels.

Evidence strength: one position set (200), one budget (1M nodes), one
thread, Hash 64, fresh hash per position. Node counts are deterministic, so
no spread from load; the numbers are screens, not acceptance.

## Method

- `cargo build --release --features nodemap` (src/nodemap.rs, hooks in
  src/search.rs behind `nm!`/`cfg`). The default build compiles none of it:
  bench 190018, as main (checked on both builds; the counters do not change
  the search). The map prints as `info string nodemap {json}` after `go`.
- Counted per search: negamax calls by requested depth x expected type
  (PV / CUT = `cut_node` / ALL = other zero-window) x observed type (exact /
  fail high / fail low); subtree size; exit reason; nodes by ply; qsearch
  nodes; each rule's eligible vs fired by depth and expected type (razor,
  RFP, NMP, ProbCut, SE, LMP, futility, quiet SEE, capture SEE); fail-low
  move loops' searched / pruned moves; cutoff move index; children by
  searched-move index and by LMR r with subtree cost; inclusive node cost of
  NMP, ProbCut, SE, first searches, LMR re-searches, PVS re-searches, root
  re-searches and aspiration re-searches; TT probe / hit / cutoff by depth;
  per-iteration nodes and aspiration fails.
- Positions: `scripts/diag/nodemap-fens.txt`, 200 middlegames (phase 8..22,
  move >= 12) at a fixed stride from the drift suite (ladder games vs peers).
- `scripts/diag/nodemap_run.py` (any UCI engine, `go nodes 1000000`,
  Threads 1); `scripts/diag/nodemap_report.py` for the tables.
- rustfish (main 1498f25 + instrumentation) on the laptop, 1 thread nice 19.
  Clover 9.1 on the desktop, 1 thread nice 19, black box: depth, seldepth and
  nodes from its info lines only. (Clover hangs on `quit` after `go nodes`
  now and then; the runner kills it after 10 s.)

## 1. Black-box comparison: the gap is a constant 2x, not a steeper slope

Median nodes to complete a depth (200 positions):

| depth | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|
| rustfish | 314 | 1.4k | 3.6k | 10.4k | 33k | 89k | 204k | 451k |
| Clover 9.1 | 94 | 254 | 1.3k | 5.6k | 17k | 43k | 99k | 190k |
| ratio | 3.3 | 5.5 | 2.7 | 1.9 | 2.0 | 2.0 | 2.1 | (2.4, survivor bias) |

Mean depth at 50k / 200k / 1M: rustfish 10.4 / 13.6 / 17.9, Clover 11.9 /
15.8 / 21.3 (this set; the 6 Dec set gave 10.3/13.7/18.5 vs 12.9/17.4/24.4).

Branching factor over the same labelled depths (geometric mean of
(N(b)/N(a))^(1/(b-a))):

| window | d4->8 | d8->12 | d12->16 | d16->20 |
|---|---|---|---|---|
| rustfish | 1.65 | 1.70 | 1.49 | 1.32 (29 pos.) |
| Clover | 2.13 | 1.68 | 1.45 | 1.33 |

At equal node budgets Clover's slope is lower (EBF fit past 10k nodes:
rustfish median 1.52, Clover 1.42), but over the same labelled depths the two
trees grow at the same rate. Ours is a constant ~2x larger at every depth
from 8 on; the factor is set in the first 8 plies and then carried. Clover,
being deeper at equal nodes, simply sits further down the falling-EBF curve.
So the depth gap is mostly a fixed per-iteration overhead, i.e. a frontier
cost, not excess branching at high remaining depth. Depth labels are
engine-specific: the overhaul should be judged on quality per node (drift
suite, blunder hit rate), not on reaching Clover's depth numbers.

Same best move at 1M nodes: 130/200.

## 2. Node map summary (rustfish, 200 x 1M nodes)

**A measurement artifact first.** A negamax call at depth <= 0 counts a node
and then hands over to qsearch, which counts the same position again. These
drops are **15.6%** of all counted nodes, so our 1M nodes are ~0.84M
positions. That explains ~1.18x of the 2x above; depth at 50k/200k with
corrected counts is 10.7 / 14.0. It also biases every `go nodes` comparison
against peers (whose convention we cannot see).

**Where the nodes are** (share of all counted nodes):

| class | share |
|---|---|
| qsearch entries | 34.7% (of which 15.6% are drop duplicates) |
| depth 1 | 25.4% (69% leave at once by RFP, 7.9% razor) |
| depth 2 | 11.2% (48% RFP, 11.5% razor) |
| depth 3..6 | 10.7% |
| depth 7+ | 2.4% |

71% of the work is at depth <= 2 or in qsearch. Each qsearch drop costs 2.2
qsearch nodes on average.

**Node types.** Expected CUT nodes fail high 94% of the time (5.8% fail
low). Expected ALL nodes fail low only 46%: most are the first child of a CUT
node or an unreduced late child of one. Expected PV: 38% exact, 37% fail
high, 25% fail low. Cutoffs come from the first move 82-99% at CUT nodes
(rising with depth), 76-87% at ALL-labelled nodes.

**Re-search and sub-search cost** (inclusive subtree nodes; nested, so they
overlap):

| sub-search | calls | share of all nodes | avg nodes |
|---|---|---|---|
| aspiration re-searches | 1151 (0.31 per completed iteration) | **17.2%** | 29.9k |
| PVS re-searches | 140k | 73.9% (nested PV chain) | 1055 |
| LMR re-searches | 298k (0.2-0.7% of first searches) | 18.7% nested; 1-3% of the work under any one depth | 126 |
| root reduced/PVS re-searches | 1677 | 7.6% | 9.1k |
| NMP | 10.5M | 22.0% | 4 |
| SE verification | 711k | 10.5% | 29 |
| ProbCut | 2.2M | 6.8% | 6 |

Share of the work under depth-d nodes spent in each (non-nested view): PVS
re-search 3-8% (rising to 8% at d9-14), LMR re-search 1-3%, NMP 14% at d3,
4-6% at d4-5, ~2% deeper, SE 1-2.6%, ProbCut ~1%.

**Pruning rules, fire rate fired/eligible (CUT | ALL):**

- RFP (depth <= 7): d1 89% | 58%, d3 45% | 16%, d5 37% | 11%, d7 30% | 9%;
  never at d8+ (RFP_MAX_DEPTH = 7).
- NMP: CUT 55% at d3-7 falling to 38% at d13+; ALL 15-29%. At ALL nodes
  three of four null-move searches are wasted.
- ProbCut: CUT 46-87%, ALL 19-37%.
- SE: extends 42% of verified TT moves at CUT nodes, 50-59% at ALL nodes.
- LMP (depth <= 3 only): d1 52% | 43%, d3 27% | 18%.
- Futility (depth <= 8): ALL 75% at d1 down to 29% at d8; CUT 65% -> 14%.
- Quiet SEE: 33-38% at d1-3, 14% at d5, 7% at d6, 0% at d7-8 (eligible but
  the depth^2 margin never fires there).
- Capture SEE: 78% at d1 down to 18% at d6.

**Fail-low move loops** (moves searched / pruned per node): d1 5.2 / 22.1,
d3 7.0 / 18.0, d4 9.4 / 17.7, d5 13.9 / 13.6, d7 19.6 / 8.5, d9 21.8 / 5.6,
d10+ ~27 / 0. Above depth 9 nothing is pruned; every legal move is searched
(reduced).

**Children by searched-move index** (share of all child subtree nodes):
idx 0 67.7%, 1 8.3%, 2 5.9%, 3-4 6.4%, 5-7 4.0%, 8-12 2.6%, 13+ 5.1%.
At each single depth from 4 to 12, children at idx >= 8 carry 5-7% of all
nodes and children at idx >= 12 carry ~5%, yet reduced moves are re-searched
only 0.2-0.5% of the time at d4+. Mean LMR r rises from 1.1 (d4) to ~3.7
(d15); 22% of children at d9+ are unreduced (first move, captures, checks
and exempt quiets: captures are never reduced).

**TT:** hit rate 10% at d1, 32% at d3, 55% at d7, 70%+ at d10+; cutoff rate
4-8% of probes at every depth. A TT move at a move-loop node gives the
first-move cutoff 56-76% of the time.

## 3. Ranked hypotheses for the overhaul

Ranked by the share of nodes they address times how directly the data
point at them.

**H1. The frontier is fat: qsearch has no futility (delta) pruning, and
depth-1/2 nodes mostly exist to be RFP'd.** Evidence: the 2x constant
offset is set by depth 8 (3.3x at d2, 5.5x at d4); qsearch is 34.7% of
nodes (19% net of duplicates) and searches every capture that is not a
losing SEE, whatever stand pat + the captured piece's value is against
alpha; 69% of depth-1 nodes exit by RFP on their first eval, i.e. the parent
paid a make/unmake and a node for a move its own futility could not see.
Experiments (each a tunable, default off): (a) qsearch futility: skip a
capture when stand_pat + value(captured) + QsFutMargin <= alpha (not in
check, not a promotion); (b) parent-side child-eval futility at depth 1-2:
the LMR block already reads the child's cached eval; prune a late quiet when
-child_eval + margin(d) <= alpha. Uncertainty: both margins are exactly
where a per-position eval-uncertainty estimate pays: a tight margin where
the net is reliable, the current behaviour where it is not.

**H2. Aspiration re-searches cost 17% of all nodes.** Evidence: 0.31 fails
per completed iteration, 30k nodes per re-search, 17.2% of nodes (the wasted
failed attempts are of the same order). Experiment: window from score
volatility (the last iterations' score swings, or an uncertainty estimate
at the root) instead of a fixed AspirationWindow; and on fail high,
re-search one ply shallower (a broadly described idea), tunable
AspFailHighReduce default 0. Uncertainty: the root window is the most direct
consumer of an uncertainty signal.

**H3. No move-count pruning above depth 3; late moves are searched to the
end at d4-9 and are almost never re-searched.** Evidence: fail-low loops at
d4-9 still search 9-22 moves; children at idx >= 8 hold 5-7% of all nodes at
each depth 4-12; LMR re-search rate 0.2-0.5% at d4+ (a reduced late move
almost never beats alpha); quiet-SEE never fires at d7-8. Experiment: extend
LMP to depth <= LmpMaxDepth (default 3 = today) with a depth-growing limit
(our own fit, e.g. from this map: pick limits that keep cutoff-index mass,
`cut_idx`, above 99.5%), and a stronger LMR term for idx >= 12 at d >= 8.
Uncertainty: prune deeper/earlier only where the static eval is reliably
below alpha (fail-low expected); keep today's limits elsewhere.

**H4. Null move at expected ALL nodes mostly fails.** Evidence: NMP succeeds
15-29% at ALL-labelled nodes vs 38-57% at CUT; NMP is 14% of the work under
depth-3 nodes and 22% of all nodes inclusive. Experiment: NmpAllMargin
(extra eval margin over beta at non-cut nodes, default 0), or a larger
reduction there. Uncertainty: require se >= beta + k * sigma at ALL nodes;
cheap and safe where sigma is small.

**H5. Reductions and RFP stop growing with depth.** Evidence: RFP is off at
d8+ (CUT nodes at d8+ leave by NMP 27-36% and ProbCut 18% instead); mean
LMR r plateaus at ~3.6 from d12; 22% of d9+ children unreduced, captures
never reduced; LMR re-search rate is at 0.2% at d10+, so the reductions
there are seldom wrong. Experiment: RFP_MAX_DEPTH as a tunable (7 -> 9-10
with the deep step), and reduce late bad captures (SEE < 0) by 1 at
d >= 6. Lower priority: these act on the deep part of the tree, where the
slope already matches Clover's.

Not a hypothesis but a fix to make first: **count each position once**
(no node increment in negamax when it drops to qsearch, or none in
qsearch for that call). 0 Elo at fixed time, bench changes, but every
fixed-node comparison (SPSA at fixed nodes, depth-at-nodes, drift suite at
50k/200k) is 15.6% off today, and NodeTm fractions use the same count.

Also worth a look: SE extends 42-59% of verified TT moves. A high extension
rate inflates the costliest subtree (idx 0 = 68% of child nodes); its
quality value is unmeasured here, so no claim.

## 4. First experiment

H1a, qsearch futility pruning, tunable QsFutMargin (0 = off, today's
search). Screen: nodemap on these 200 positions at 1M nodes (qsearch share,
depth at 50k/200k/1M, best-move agreement with a 20M-node reference) and
the drift suite at 50k/200k for blunder hit rate; then the usual STC SPRT
with the margin from a short local sweep. It addresses the largest node
class, costs one compare per capture, and is the simplest place to plug an
uncertainty estimate in later (margin = base + k * sigma).

## Reproduce

```
cargo build --release --features nodemap && cp target/release/rustfish /tmp/rf-nodemap
python3 scripts/diag/nodemap_run.py --engine /tmp/rf-nodemap --nodes 1000000 --out nm-main.jsonl
python3 scripts/diag/nodemap_run.py --engine <peer> --nodes 1000000 --out nm-peer.jsonl
python3 scripts/diag/nodemap_report.py --map nm-main.jsonl --peer peer=nm-peer.jsonl
```

200 positions at 1M nodes take well under an hour on one thread per engine.
Output is ~45 KB per position (peers: ~1 KB).
