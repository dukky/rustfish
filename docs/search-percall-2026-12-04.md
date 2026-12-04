# Search per-call diagnosis, 2026-12-04

Question: where do our nodes go on current main, which mechanisms look
miscalibrated by our own measurements, and which mechanism-level changes
follow from that (aimed at the per-node gap to Clover 9.1: eval ahead at
depth 1, -136 at 200k nodes on 27 Nov).

**Gauge today (run 47354046956, main 44f8b0e, 200k nodes, 792 games):
-115.0 [-128.4, -102.0]** (W96 D347 L349), +21 per node since 27 Nov
(gen 13 net, rule50 scaling). In equal-work units (our count includes
~16% depth-0 hand-offs, see below) roughly -100.

Rules kept: other engines are benchmarks only; nothing here was read from
or modelled on another engine's code, formulas or constants. Every number
below is from our own counters.

## Method

- **Build:** branch `search-diag-percall` = main 44f8b0e + `src/diagpc.rs`
  (counters dumped as JSON to `$RF_DIAG` after every `go`) and hooks in
  `negamax_body` / `quiescence` (applied by `scripts/diag/percall/instr.py`
  and `instr2.py`). Default behaviour is bench-identical to main (176388).
  - `RF_VERIFY=N`: 1 in N prune decisions (by a hash of key and move, so
    it is the same decision on a rerun) is re-searched for real: pruned
    moves at depth-1 with a null window at alpha, pruned nodes (razor, RFP,
    null move, ProbCut) by re-entering the node with only that prune
    disabled. "Error" = the real search would have changed the bound
    (raised alpha / failed to reach beta). Reduced late moves that failed
    low are re-searched at full depth the same way.
  - Knobs `RF_K0..4` (ProbCut min depth / reduction, RFP max depth, NMP
    eval reduction) for counterfactuals.
- **Positions:** the 962-position set (diag-mid300 + diag-suite FENs),
  `ucinewgame` + `go depth 13`, Hash 64, 1 thread. 179M counted nodes.
- **Analysis:** `scripts/diag/percall/an.py` (node/exits/LMR/prunes),
  `anf.py` (late-move features), `anmb.py` (margin buckets).

Caveat: fixed-depth counters are not Elo. Conditional rates (e.g. raise
rate by a feature) show where a signal is, not that acting on it pays;
games decide (screens below, LTC on CI).

## Where the nodes go (depth 13, 962 positions)

| part | share of counted nodes |
|---|---|
| negamax, depth >= 1 | 48.9% |
| depth-0 hand-offs (negamax entry that only calls qsearch) | 16.1% |
| qsearch | 35.0% (stand-pat cut 51%, 0.44 moves per qnode) |

Negamax nodes by depth remaining: d1 54%, d2 23%, d3 10%, d4 5.7%,
d5 3.1%, d6+ 4.9%. Node types: CUT ~70%, ALL ~21-30%, PV 0.4-12%.

Exits (% of nodes of that type and depth; selected):

| type, depth | TT | razor | RFP | NMP | ProbCut | multicut | fail high 1st | fail high later | fail low |
|---|---|---|---|---|---|---|---|---|---|
| CUT d1 | 4.6 | 2.6 | 81.4 | - | - | - | 7.3 | 1.7 | 2.3 |
| CUT d3 | 9.2 | - | 32.1 | 15.9 | - | - | 32.3 | 4.1 | 6.4 |
| CUT d6 | 5.8 | - | 22.7 | 22.8 | 11.7 | - | 27.7 | 3.3 | 5.9 |
| CUT d9-10 | 5.6 | - | - | 25.1 | 22.8 | 8.5 | 30.5 | 1.8 | 5.6 |
| ALL d1 | 3.9 | 22.7 | 39.3 | - | - | - | 12.4 | 4.5 | 16.9 |
| ALL d2 | 4.6 | 27.6 | 22.0 | - | - | - | 15.5 | 5.3 | 24.3 |
| ALL d4 | **19.8** | - | 9.1 | 4.0 | - | - | 21.2 | 5.6 | 39.2 |
| ALL d9-10 | 3.4 | - | - | 4.8 | 7.8 | 1.7 | 16.0 | 4.0 | 61.0 |

- ALL d4's 19.8% TT exits are the IIR rule (a moveless entry one ply
  shallower suffices): mostly LMR re-searches of r=1 children that hit the
  reduced search's own entry. Consistent, not a bug: the re-search would
  run at the same depth after IIR.
- Inclusive subtree shares (overlapping across levels): null-move searches
  14.2%, singular verification 7.3%, ProbCut 3.6%, LMR re-searches 13.4%.
- Null move: tried 2.5M times at d3, cut rate falls with depth: 40-43%
  (d3-5) -> 34% (d8) -> 33% (d9-10).
- ProbCut (d5+): when the qsearch stage passes, the shallow search agrees
  96.6-98.7% of the time; cuts at 43-72% of the nodes that try it.
- Singular extension (d8+): singular 50-56% of tries, multi-cut 16-24%,
  negative extension 7-10% (SE is owned by `se-cheap-*` and SPSA 2b).
- Searched late moves (idx > 0), cut rate by stage, d4 / d6 / d9-10:
  good captures 9.2 / 6.7 / 3.1%; priority quiets 5.8 / 4.9 / 2.1%;
  plain quiets 0.4 / 0.2 / 0.1%; bad captures 1.0 / 0.8 / 0.3%.
- LMR: of reduced moves whose reduced search beats alpha, the full-depth
  re-search confirms 47-92% at r1-2 but only 23-50% at r4-5 (normal).

## Prune error rates (1/8 sampled, depth 13)

| prune | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9-13 |
|---|---|---|---|---|---|---|---|---|---|
| razor (big = >100 cp off) | **2.20 (1.18)** | **1.58 (0.67)** | | | | | | | |
| RFP | 1.22 | 0.68 | 0.06 | 0.05 | 0.01 | 0.00 | 0.02 | | |
| LMP | 0.75 | 0.48 | 0.33 | | | | | | |
| move futility | 0.16 | 0.04 | 0.01 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | |
| SEE quiet | 0.48 | 0.31 | 0.12 | 0.07 | 0.01 | 0.01 | | | |
| SEE capture | 0.81 | 0.49 | 0.27 | 0.19 | 0.18 | 0.13 | | | |
| null move (none > 100 cp off) | | | 0.51 | 0.35 | 0.34 | 0.48 | 0.40 | 0.26 | 0.17 |
| ProbCut | | | | (0.28 at d4, knob) | 0.21 | 0.07 | 0.05 | 0.01 | 0.03-0.08 |
| LMR (reduced, failed low) | | | 0.37 | 0.35 | 0.28 | 0.27 | 0.27 | 0.23 | 0.19-0.20 |

Same picture as the 22 Nov audit: move futility d3+, RFP d3+, SEE-quiet
d5+ and ProbCut are essentially error-free (loose); razoring is the
largest error source. Margin tightening was already tried and lost
(`tree-pruning-stack` H0 -2.76), so no branch here repeats it.

## Null move and razoring by margin (1/8 sampled)

Null move, by static eval - beta (50 cp buckets): tries, cut rate, and
the share of cutoffs a real search contradicts.

| node, depth | [0,50) | [50,100) | [100,150) | [150,200) | [200,250) | >= 350 |
|---|---|---|---|---|---|---|
| CUT d3-5 | 1.07M, cut 8.7%, wrong 3.0% | 1.56M, 38.5%, 0.68% | 1.50M, 58.9%, 0.17% | 66.1%, 0.08% | 66.2%, 0.02% | 66.4%, 0.00% |
| ALL d3-5 | 0.39M, cut 4.5%, wrong **13.4%** | 0.35M, 28.1%, 2.15% | 0.28M, 47.3%, 1.07% | 54.8%, 0.32% | 56.5%, 0.00% | 49.8%, 0.00% |
| CUT d6+ | 0.33M, cut 9.8%, wrong 2.3% | 0.39M, 33.7%, 0.80% | 0.33M, 52.8%, 0.26% | 57.6%, 0.12% | 54.4%, 0.05% | 51.7%, 0.01% |
| ALL d6+ | 0.12M, cut 4.7%, wrong **19.4%** | 0.09M, 26.3%, 3.98% | 0.07M, 46.2%, 1.12% | 54.3%, 0.12% | 54.4%, 0.14% | 47.7%, 0.00% |

- **Miscalibrated:** 1.9M of 11.5M null-move tries start with the eval
  less than 50 cp above beta; 90-95% of them fail, and the few cutoffs
  are the wrong ones (3-19%). The entry gate (eval >= beta since 7 Nov,
  when moving it up from beta - margin gained +8.2) wants to sit above
  beta. -> `search-nmp-margin`.
- The cut rate does not rise past ~150 cp (it falls a little above
  250 cp), so an eval-scaled extra null reduction is not what these
  numbers ask for.

Razoring (depth 1-2), by how far the eval is past the margin
(alpha - eval - margin, 25 cp buckets): share of razor prunes a full
search contradicts.

| node | 0-25 | 25-50 | 50-75 | 75-100 | 100-125 | 125-150 | 150-175 | 175+ |
|---|---|---|---|---|---|---|---|---|
| CUT | **10.5%** | 8.9% | 7.7% | 6.6% | 5.8% | 4.5% | 4.0% | 1.45% |
| ALL | 5.0% | 4.3% | 3.5% | 3.1% | 2.9% | 2.4% | 2.1% | 0.72% |

- **Miscalibrated at CUT nodes:** twice the ALL-node error at every
  distance; an expected cut node with its eval far below alpha is a
  node-type misprediction. -> `search-razor-cut-margin`.
- Razoring and move futility share `FutilityMarginD1/D2`, yet razoring
  errs 1.6-2.2% and move futility 0.0-0.16%: one SPSA parameter is
  pulled two ways (see SPSA notes).

## Late-move signals LMR does not use

Reduced late quiets (r >= 1), share whose final score raises alpha, by a
feature (CUT / ALL nodes; depth buckets 3-5, 6-8, 9+):

| feature | bucket | CUT d3-5 | CUT d6-8 | CUT d9+ | ALL d3-5 | ALL d6-8 | ALL d9+ |
|---|---|---|---|---|---|---|---|
| all reduced late quiets | - | 1.61% | 0.62% | 0.38% | 0.09% | 0.12% | 0.07% |
| **improving** | no | 0.98% | 0.38% | 0.26% | 0.07% | 0.09% | 0.06% |
| | yes | 2.83% | 0.96% | 0.58% | 0.20% | 0.26% | 0.20% |
| **opponent eval swing** (our eval + theirs before their move) | < -60 | 0.96% | 0.30% | 0.16% | 0.02% | 0.02% | 0.01% |
| | -20..20 | 0.93% | 0.36% | 0.21% | 0.09% | 0.13% | 0.10% |
| | 20..60 | 2.00% | 0.71% | 0.45% | 0.15% | 0.20% | 0.15% |
| | > 60 | 3.92% | 1.42% | 1.04% | 0.18% | 0.24% | 0.24% |
| **earlier moves refuted by a searched reply** | 0 | 0.73% | 0.26% | 0.07% | 0.02% | 0.02% | 0.01% |
| | 1 | 0.98% | 0.41% | 0.27% | 0.03% | 0.04% | 0.02% |
| | 3 | 2.69% | 1.15% | 0.84% | 0.09% | 0.09% | 0.07% |
| | 5+ | 1.44% | 0.46% | 0.25% | 0.27% | 0.20% | 0.11% |
| node reached by a reduced search (parent r) | 0 / 1 / 2 / 3 / 4 | 1.38 / 2.51 / 3.21 / 3.63 / 5.71% | 0.56 / 1.26 / 1.47 / 1.19 / 1.99% | 0.36 / 1.08 / 1.63% (r 0-2) | - | - | - |

- **Improving** splits the raise rate 2.2-3x at every depth and node type,
  and LMR ignores it: `LmrNotImproving` (whole plies) went 1 -> 0 inside
  the round-14 SPSA package (it had passed alone, +5.1 STC, 9 Nov).
  -> `search-lmr-not-improving`.
- **Opponent eval swing** (new): when the opponent's last move lost more
  than 60 cp by the two static evals, our late quiets raise alpha 2-5x
  more often than at a neutral swing. Not used anywhere.
  -> `search-lmr-opp-swing` (reduce less).
- **No earlier move refuted by a searched reply** (new): when every
  earlier move fell to the child's TT, RFP, null move, ProbCut or razor,
  late quiets raise alpha 2-6x less often (4-17% of reduced late quiets).
  -> `search-lmr-no-refutation` (reduce more). The count is not monotone
  above 3 (it tracks the move index too), so only the zero bucket is used.
- Node reached by a reduced search: late quiets there raise alpha 2-4x
  more often (all such nodes are CUT; a raise there is the parent's
  reduced move failing low as expected), so no direction follows; not
  used.
- TT-move kind (none / capture / quiet) moves the rate by under 1.5x:
  not used (and `ttcapture-lmr` was rejected before).

## Counterfactuals measured and dropped

- **ProbCut from depth 4** (knob): nodes +0.2% (sum) / -0.2% (geomean) at
  depth 13, errors 0.28% at d4. It replaces other cutoffs (null move,
  RFP); no node lever. Not branched.

## Branches

All off main (44f8b0e era; main has since gained only plan.md commits),
pushed, one idea each, `Bench:` trailer, measured rationale in the commit
message. Screens: local fastchess, 50k nodes per move, UHO book, -repeat,
SPRT [0, 10] reported, 1 thread each while the TT grid ran (laptop load
~35), candidate vs a main build (bench 176388).

| branch | idea | bench | screen | recommendation |
|---|---|---|---|---|
| `search-lmr-not-improving` a7a99f3 | LMR +1 ply when not improving (LmrNotImproving 0 -> 1) | 147144 | **+3.1 +- 9.0** (2000 g, LLR -0.89, ptnml 22/244/456/250/28) | weak positive, inconclusive: LTC only as a cheap check; -17% nodes at fixed depth, so it may gain more with time than at fixed nodes |
| `search-nmp-margin` d7b1456 | null move only when eval >= beta + 30 (NmpEvalMargin) | 182950 | **H0 -5.2 +- 11.4** (1130 g) | drop the branch; keep the NmpEvalMargin idea for SPSA (fixed 30 loses at 50k nodes: the lost 9% cutoffs cost more than the saved qsearch-level null searches) |
| `search-lmr-opp-swing` fae86e0 | LMR -1 ply after an opponent eval swing > 60 cp | 175750 | not screened (no CPU time) | pending: screen before LTC |
| `search-lmr-no-refutation` 0a10023 | LMR +1 ply while no earlier move was refuted by a searched reply | 175756 | not screened | pending: screen before LTC |
| `search-razor-cut-margin` 36dbb89 | razor margin +150 cp at expected cut nodes | 180338 | not screened | pending: screen before LTC |
| `search-diag-percall` 1cfa025 | tooling only, not for merge | 176388 | - | keep |

Screen command for the pending three (after the laptop is free):
`/tmp/spc/screen.sh <name> <cand binary> <main binary> nodes=50000 7 1000`
(script copy in this doc's branch is not needed: it is the fixednodes.sh
kit with a fixed game count).

## For the SPSA stages

- **Decouple razoring from move futility.** Both use FutilityMarginD1/D2;
  razoring errs 1.6-2.2% (10.5% near the margin at CUT nodes), move
  futility 0.0-0.16%. Give razoring its own RazorMarginD1/D2 (defaults =
  today's values, bench-identical) so SPSA can widen one and tighten the
  other.
- **NmpEvalMargin** (on `search-nmp-margin`, range 0-150): fixed 30 lost
  at 50k nodes, but the bucket data are lopsided enough that a small
  value may still pay; let SPSA find it (start 0, c ~10).
- If the pending branches pass: LmrSwing1024 / LmrSwingMargin,
  LmrNoRefutation1024, RazorCutMargin are tunables already.
- LmrNotImproving is whole plies in SearchParams; a 1/1024 version would
  let SPSA move it in fractions (all other LMR terms are whole plies at
  default, so with round-half-up only +-1024 steps change anything today).
- ProbCut: the shallow search confirms 97-98% of qsearch passes; ProbCut
  from depth 4 saves no nodes. Not a lever; PROBCUT_REDUCTION could join a
  stage only if cheap.
