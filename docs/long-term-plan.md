# Long-term plan: December 2026 and beyond

**`plan.md` stays the main plan**: what is running, what is next, results.
This page holds the longer view (to the end of 2026 and after): the
workstreams, their decision points and ideas not yet scheduled. Written
3 Dec 2026 from the owner's direction that evening; update it when a
decision point resolves.

## Update 11 Dec (read first; supersedes the 4 Dec sections below)

- **Data:** T80 is accepted and in the mix since gen 14; volume is no longer the limit. Fresh own datagen added nothing in g20 (-4.8 at 200k nodes) and stays off. Data work is now selection/efficiency, not volume.
- **Eval vs search:** pure static eval is level-to-better than Clover 9.1 (log-loss -0.0079, ranking tied); at depth 1 we are +78, at 200k nodes -94.8. The deficit is search: roughly 2x shallow-tree cost, qsearch 34.7% of nodes, 15.6% node double-counting and 17% aspiration re-searches. Search/selectivity is the main workstream.
- **Net:** g18 WDL-skip 4 is main (+6.03 STC); H1024 recipes are near flat (g21 gate +2.59, failed); H512 distillation was killed (no game gain and H512 is not faster in the engine). H1536 is the one live net bet: full run due 12 Dec, gate the unrounded net first. GPU idles by default after H1536 and loss-select; a net job needs a stated expected gain.
- **Killed; do not reschedule:** learned LMR/prune rules (1.7% precision), eval-uncertainty margins, learned time management (+2.8% vs a 10% bar), the drift suite as a pre-queue screen, i8x4 rounding at H1024 (-6.4), and the full learned policy/ordering path (cost/precision envelope closed).
- **Strength and targets:** current estimate ~3678-3681 CCRL (last unscaled ladder 3669 plus g18, coupling-history and stack 1); the first CCRL-normalised ladder is a new baseline. 3700 is a release milestone, not the end: top 10 is ~3751, strongest from-scratch/own-trainer ~3770+, and Stockfish-class zero-dependency >3791. The calendar runs into 2027, not a December 2026 finish.
- **Measurement:** fixed-node move-choice screens are triage only; CI game gates and SPRTs decide. Ladders are CCRL-normalised from 11 Dec; do not compare the old 3669 with the new baseline.

## Update 4 Dec (historical; sections below are from 3 Dec)

- **T80 arms:** own + T80 mix won (+28.7 at 200k nodes); T80 alone lost (scale and coverage mismatch with our search).
  Labels-vs-positions test runs Sat 5 Dec; the owner decides T80 after it.
- **Threat inputs: closed** (same small gain as gen 8, not worth the speed).
- **Run A** (1 epoch, mixed data, 1.4 GPU h) beat gen 13 by +9.1: training length is cheap, so gen 14 became a
  samples frontier (4 and 2 epochs overnight). Faster iteration is now the plan, not one big generation per week.
- **More T80:** Jan-Jun 2024 packed (Mar = held-out val); 2023 (~100B positions) is available if T80 keeps paying.
- **Search:** Clover gauge -115 per node (from -136); SPSA stage 2b long run; TT and SE constants now our own (LTC queue).
- **Trainer:** 250 W +15%, maths flags +7%; keep training inputs on SSD.
- The calendar below is superseded by `plan.md`'s ranked table.

## Where we are (3 Dec)

- **Strength:** ~3634 CCRL Blitz (pooled TB ladders on gen 13); Clover 9.1
  is 3725, top 10 is 3751.
- **The Clover gap is search, not eval.** At depth 1 our eval beats Clover's
  (+91, 19 Nov); at 200k nodes per move we lose -136 (27 Nov, gen 12). We need
  2.0-3.8x Clover's nodes to equal depth: x1.26 node counting, x1.53
  singular extensions, x1.27 the rest (less reduction at expected-ALL nodes).
  Ordering is not the gap (a perfect order saves only 2-5% of nodes at
  depth >= 6).
- **Data returns have flattened for our kind of data.** +35% data gave +27
  (gen 4, 0.7B pool); +17% gave ~+3 at LTC (gen 12, 7.8B pool): from ~60 to
  ~13 Elo per doubling. The desktop makes ~340M positions/day, so doubling
  the 9B pool takes ~26 days for ~+13. Rented CPU (Hetzner, 28 Nov) costs
  ~EUR 31-36 per 1B, 5-7x the desktop. Deeper labels were ~no gain, but only
  in 100M-sample fine-tunes (a screen, not a verdict).

## Resources and constraints

- **GPU (1080 Ti, 150 W cap):** overnight is best. The owner uses the PC on
  Friday evenings, Saturday late afternoon/evening and possibly Sunday
  daytime, and says when an evening is free. A full generation is ~40 h
  (split it across nights by stages); a reduced-scale arm is 1-4 h.
- **Desktop CPU (12 threads):** SPSA for now (owner, 3 Dec); datagen
  resumes only if the T80 decision keeps own data as the main source.
- **CI (GitHub Actions):** tests only: the merge queue (LTC for search),
  SPSA, ladders, the Clover per-node gauge.
- **Usage:** spread thinly over the month. Prefer token-free compute (queue,
  SPSA, GPU chains); one agent at a time unless the owner asks for more.

## Workstreams to 31 Dec

### 1. Search: closing the per-node gap (biggest lever toward Clover)
- **SPSA v2** (owner spec, 3 Dec): 18 shards x 6 pairs, mean combine, bulk at
  8+0.08, fixed nodes for search constants, few params per stage, a pilot to
  calibrate step sizes, then ~40k iterations; winners validated by STC SPRT
  and then 60+0.6. Stages:
  - stage 1: the 9 continuous pruning margins;
  - stage 2a: the fractional LMR group;
  - stage 2b: SE, ProbCut, SEE, history and aspiration constants (all in
    `src/tunables.rs`).
  Re-tune after every net change that moves the eval scale.
- **A cheaper singular extension:** keep the signal (removing SE costs -47 at
  fixed nodes) but cut its cost, which is x1.53 nodes at d12. Ideas: a
  shallower verification depth, caching or reusing singular verdicts across
  iterations, limiting SE by node type. Design fresh: the clean-room rewrite
  must be our own.
- **Expected-ALL nodes:** reduce more, but only where the LMR-protection
  score (82% top-1 on the oracle-best move) says the move is safe.
- **Gauge:** run the 200k-node Clover gauge after each net merge and every
  ~3 search merges.

### 2. Data: T80 decision (experiment armed 3 Dec)
- **Arms** (reduced scale, gen 13 shape; `gpu-jobs/t80arms.sh`), each against
  ctl13 (own data):
  - T1: final stage on T80 only;
  - T3: final stage on own + T80;
  - T2: whole chain on T80 only.
- **Data:** Lc0 test80 Jan + Feb 2024, ~4.2B positions, streamed and packed
  with no binpack on disk.
- **Readout:** best-scale val losses (own val sets: a T80 net may look worse
  there, so games decide), then 200k-node SPRTs vs ctl13 on CI.
- **Decision (owner):**
  - If T80 wins clearly: gen 14 on T80 or a mix, and settle the ODbL
    attribution and the "from scratch" wording before any release.
    Desktop CPU stays on SPSA; a larger T80 pool needs more disk (34 GB free
    on 3 Dec).
  - If not: datagen resumes on the gen 13 engine with `rule50div=2000`.
    Consider a bigger label test (deeper labels at full final-stage scale) or
    opening diversity instead of more of the same.

### 3. Net architecture
- **Threat inputs** (A3, agent running 3 Dec): val loss and NPS vs ctl13; bake
  into gen 14 if they pay net of their speed cost.
- **Gen 14** once threats and T80 are decided: one generation that combines
  the winners (~40 h GPU over several nights).
- **NPS of the head** at short TC: any exact speedup lands as `:speedup`.

### 4. Measurement and release
- **Ladder** after each merge batch (pool with the previous same-settings
  ladder); a 4-thread LTC/ladder (CCRL also has 4CPU lists).
- **Release: Rustduck 1.0 at ~3700** (owner, 3 Dec); checklist in
  `docs/ccrl-submission.md` (provenance items 2-3 first; T80 adds an ODbL notice).

## Rough calendar (decisions in bold)

| When | GPU (nights) | Desktop CPU | CI | Decision |
|---|---|---|---|---|
| Thu 3 - Fri 4 Dec | threat arm, then T80 arms | SPSA 2a pilot | gen 13c LTC, SPSA 1 pilot, ladder, B4/B2 | **threats yes/no** (Fri morning) |
| Fri 4 - Sun 6 | T80 follow-ups or idle (owner evenings) | SPSA 2a long run | SPSA 1 long run, T80 SPRTs, Clover gauge | **T80 yes/no** (~Sat) |
| 7 - 13 Dec | gen 14 stages (nights) | SPSA 2b | SPSA winners -> LTC, search branches | gen 14 contents |
| 14 - 20 Dec | gen 14 final stage, gates | SPSA re-tune on gen 14 | net-gate + LTC, ladder | merge gen 14 |
| 21 - 31 Dec | next arm (capacity or data) | as decided | ladders, gauge | 2027 direction |

## Ideas for later (not scheduled)

- Fully fractional LMR table (tune the base formula in 1/1024 ply, not only
  the adjustments).
- A small learned move-protection scorer in LMR: **closed** (1.7% precision; bets 0+4 killed).
- Larger capacity: H1536 shape LTC passed +6.85; full net due 12 Dec, gate unrounded first. GPU idles after H1536 and loss-select unless a stated expected gain.
- DFRC and opening diversity in datagen; hard-example weighting: lower priority. Accuracy/uncertainty head: **killed in this form** (weak predictability, no in-search gain).
- Lichess bot redeploy: black-book fix only; time fix failed nonreg; public release still owner-gated.
