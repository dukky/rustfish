# Evaluating less: measurements, literature, candidates (12 Dec 2026)

Question (owner): can we win speed by doing fewer or cheaper NNUE
evaluations and accumulator updates per node? Profile context (x86, H1536
net): NNUE is ~47% of time (fused update + pairwise 21.7%, sparse head L1
15.8%, refresh 4.7%).

Short answer: the structural "evaluate less" techniques are all in place
already (lazy accumulator updates, finny-table refreshes, TT static eval,
eval cache, no eval in check, TT cutoff before eval). What remains is
**capacity**: in long searches 8.4% of NNUE evals recompute a position that
was evaluated earlier in the same search and evicted from the 8 MB eval
cache. A 32 MB cache removes ~57% of those (exact change, branch
`speed-evalcache-22`). Nothing else measured offers >= 2% exact.

## 1. Measurements

Counter build: `cargo build --release --features evalstats` on branch
`research/eval-less` (src/stats.rs; the default build is unchanged, bench
177031). Counters print after `bench`; `statsreset` / `statsdump` UCI
commands bracket longer searches. Workload: 4 positions (3 middlegames, 1
pawn endgame), `go nodes 12000000` each, 1 thread, Hash 256, `ucinewgame`
between positions (48M counted nodes; the counted node total includes the
known double counting at the main-search -> qsearch handover). bench 13
(1.36M nodes) gives the same proportions.

### Main search (27.25M node entries past the repetition checks)

| | PV | cut | all | total |
|---|---|---|---|---|
| entries | 21k | 19.81M | 7.42M | 27.25M |
| TT cutoff before any eval | 0 | 2.21M | 1.14M | 3.35M (12.3%) |
| in check (no eval) | 0.5k | 0.67M | 0.32M | 0.99M (3.6%) |
| eval from TT entry | 19k | 3.64M | 2.35M | 6.00M |
| eval from eval cache | 1k | 9.37M | 0.42M | 9.78M |
| eval computed (NNUE) | 1k | 3.92M | 3.20M | 7.12M |
| razoring -> qsearch | 0 | 0.34M | 0.92M | 1.26M |
| RFP cutoff (returns the eval) | 0 | 10.69M | 1.50M | 12.20M |
| reached the move loop | 21k | 5.07M | 3.75M | 8.83M |

Cut nodes mostly hit the eval cache because the parent's LMR child-eval
term already evaluated them (below). Every evaluated node uses its eval:
RFP / razoring decide on it directly, and nodes that reach the move loop use
it for futility, LMP, LMR (improving) and correction history. There is no
population of "evaluated but unused" nodes to remove.

### Quiescence (14.33M nodes)

| | count | share |
|---|---|---|
| TT cutoff | 1.34M | 9.3% |
| in check | 0.32M | 2.2% |
| eval from TT / cache / NNUE | 0.65M / 1.52M / 10.50M | NNUE = 83% of evaluating nodes |
| stand-pat cutoff | 6.71M | 47% |
| no child searched (eval is the result) | 1.94M | 14% |

### LMR child eval (`LmrChildEval` term)

10.52M calls: 3.76M cache hits, 6.76M computed; 95% of the computed ones
are consumed by the child's own eval-cache lookup right after (0.34M, 1.4%
of all NNUE evals, are wasted because the child cut off first). So this
term moves evals earlier rather than adding them.

### Who computes NNUE evals (24.38M = 0.51 per counted node)

qsearch 10.50M (43%), main-search nodes 7.12M (29%), LMR child eval 6.76M
(28%).

### Accumulator work

| | count | |
|---|---|---|
| `push_move` (deltas recorded) | 37.72M | |
| plies materialised (`apply_delta`) | 26.60M | 70.5% of pushes; 29.5% never touched (lazy updates working) |
| perspective refreshes (finny table) | 2.94M | 11% of applies |
| pending plies at eval: 0 / 1 / 2 / >= 3 | 3.1% / 89.1% / 5.7% / 2.2% | fused last-ply update covers 89% |

### Eval cache

39.45M lookups, 38.2% hits. 2.05M computed evals (8.4% of all NNUE evals)
were of a key already evaluated earlier in the same search (evicted from
the TT and the 8 MB direct-mapped cache). A key ignoring castling / en
passant rights would add only 10k hits (0.04%): not worth it.

| eval cache | NNUE evals | re-evaluations |
|---|---|---|
| 8 MB (1M entries, main) | 24.38M | 2.05M |
| 32 MB (4M entries) | 23.21M (-4.8%) | 0.88M |
| unbounded (upper bound) | 22.33M (-8.4%) | 0 |

## 2. Literature scan (techniques, not code)

| Technique | Source (public description) | Verdict in the literature | Rustduck |
|---|---|---|---|
| Incremental accumulator updates | NNUE design (Nasu 2018; CPW "NNUE") | essential | have |
| Lazy / deferred updates (record the delta at make, materialise when an eval is needed) | CPW NNUE; Stockfish and many engines' write-ups | standard, clear win | have (29.5% of pushes never applied) |
| Accumulator refresh cache per king bucket ("finny table") | engine dev discussions 2024, several engines' READMEs | standard with king buckets | have (refresh 4.7% of x86 time) |
| Static eval stored in TT | CPW "Transposition Table" | standard | have |
| Eval hash / cache | CPW "Evaluation Hash Table" | useful, size matters; some engines dropped it once the TT carries static eval | have (8 MB, too small for long searches: see above) |
| No static eval in check | common practice | standard | have |
| TT probe and cutoff before evaluating | common practice | standard | have |
| Fused last-ply update + output layer | engine optimisation write-ups | win when chains are short | have (89% chain 1) |
| Lazy evaluation (skip the full eval when a cheap bound is far outside the window) | CPW "Lazy Evaluation" (HCE era) | worked for HCE; with NNUE replaced by a cheaper approximation: Stockfish 16.1 added a small second net for positions with a large simple-eval imbalance, Stockfish 19 retired it again (release notes) | not done; needs a second net, and the small net was eventually a net loss for its inventors |
| Qsearch delta / futility pruning (skip captures that cannot reach alpha: fewer child evals) | CPW "Delta Pruning" | standard gain in most engines | tried 11 Dec (`qs-futility`, 87af028): loses at every margin at fixed nodes; eval-scale mismatch suspected (plan.md) |
| Store stand-pat / RFP results in the TT | common practice | small, engine-dependent | not done; behaviour-changing; the 32 MB cache captures the eval reuse part exactly |
| Shared eval cache across SMP threads | general lockless-hash practice | untested here | idea (entries are single u64s, so lockless sharing is safe); only helps Threads > 1 |

## 3. What was tried

| Branch | Change | Class | Result |
|---|---|---|---|
| `research/eval-less` | `evalstats` counter feature + this doc | tooling, bench-identical | for review (default build untouched) |
| `speed-evalcache-22` | eval cache 1M -> 4M entries (8 -> 32 MB per thread) | exact (bench 177031, evalhash identical, perfttest 8/8, selftest 100 ok, cargo test ok) | see below |

Laptop NEON, interleaved 4M-node searches on the 4 positions, Hash 256
(machine loaded by other work, load average 9-13, so wide errors):

| run | 21 bits (16 MB) | 22 bits (32 MB) | 23 bits (64 MB) |
|---|---|---|---|
| 8 rounds | +4.9% +/- 1.7 | +6.6% +/- 2.7 | |
| 6 rounds | | +3.2% +/- 3.4 | -0.4% +/- 4.9 |

CI x86 (`speedab`, bench 22, 4 rounds x 8 shards, AVX-512 and AVX2): run 48973066649, 8 runners
(EPYC 7763 / 9V45 / 9V74, Xeon 8370C / 8573C / 6975P): median ratio to main
over the 14 runner x SIMD cells, mean **+0.76%** (range -1.38..+2.75), while
the main-vs-main A/A cells average -0.34%: about **+1.1%** net at bench 22
(~1.7M nodes per position, so little eviction pressure). Exact on every
runner (bench and evalhash OK).

Reading: the x86 gain at bench 22 is below the 2% speedup bar; the gain
grows with search length (laptop 4M-node searches +3..+7%), and game
searches are longer still and keep the cache across moves. Recommendation:
queue as `:speedup` only if the coordinator accepts the long-search
evidence; otherwise park it.

Notes: short benches (depth <= 16) clear the cache per position and barely
evict, so the gain shows only in long searches and games (where the cache
also persists across moves). Memory cost +24 MB per search thread.

Considered and not built (< 2% upper bound from the counters): LMR child
eval reading the child's TT static eval first (<= 1.4% of evals), a
castling/ep-free cache key (0.04%), fusing two pending plies in one pass
(chains >= 2 are 7.9% of evals and the intermediate ply must be written
anyway).

## 4. Where the remaining NNUE time is

Evaluating less is close to exhausted: each evaluating node needs its eval,
lazy updates already skip 29.5% of deltas and the eval cache plus TT supply
69% of main-search evals. The remaining lever is the cost per eval (the
fused update and the head's L1, the x86 speed round) and search changes that
visit fewer nodes. Optional next steps: a shared eval cache for Threads > 1
(measure on SMP games), and storing stand-pat results in the TT (STC/LTC
screen; low expected value now that the bigger cache holds those evals).
