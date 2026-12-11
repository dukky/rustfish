# Provenance review

This is the public record of where Rustduck's (formerly rustfish's) search code and constants come from: what was checked,
what was found, what changed and what is still open. It summarises the internal review of 4 Dec 2026
(kept in full on branch `provenance-review`) and is updated as items close. Last update: 11 Dec 2026
(everything merged up to main `f5e7385`/`943bef0`; see "Changes merged since 6 Dec 2026" below).

## What was checked and how

All engine code was written for this project; no code was copied from other engines. Because most of
it was written by AI coding agents (see the README's AI disclosure), we also checked the *values* in
the code: an agent can reproduce a well-known engine's constants from memory without copying a line.
The review went through the search's distinctive formulas and numbers, compared them with published
descriptions (Chess Programming Wiki, papers) and with well-known public engines, and sorted each into:

- **Keep**: a published, generic technique in our own expression, or values we measured ourselves.
- **Retune**: the technique is generic, but a specific value or combination of values matches a public
  engine and was not derived here. These are replaced by values we measure ourselves.
- **Rewrite**: a distinctive structure or text taken from elsewhere. None was found in code; one comment
  named another engine (item 2c).

## Items

| # | Item | Finding | Status |
|---|---|---|---|
| 2a | TT victim choice (depth minus a per-search age penalty) | Textbook structure (Chess Programming Wiki, "Replacement Strategies"). The age weight of 8 plies per search matched Stockfish's value and was not derived here. | **Replaced by our own value: 10.** A node-count grid's pair (age 4, slack 8) lost a non-regression test (-3.8 Elo [-6.7, -1.0], 15,552 games). An Elo grid followed (200k nodes, 2 MB hash, 1,200 games per value, one value changed): age 6 -4.3 +/- 10.5, age 10 +9.0 +/- 9.9 against 8. Age 10 passed a non-regression test (+1.7 [-3.5, +6.9], 4,032 games) and is on main since 7 Dec 2026. |
| 2b | TT same-key overwrite slack | Textbook rule ("keep a clearly deeper entry from this search"); the slack of 4 plies matched Stockfish's value. | **Kept after our own measurement.** In the same Elo grid, slacks of 2 and 6 measured -0.9 +/- 10.6 and +2.3 +/- 10.6 against 4: no better, so 4 stays. |
| 2c | A comment in `src/tt.rs` described the slack as "Stockfish-style" | The comment was accurate about where the value came from. | Rewritten to state the history: the slack matches Stockfish's value and was kept after our own grid; the age weight comes from our grid. |
| 3a | Quiet history indexed by whether the from- and to-squares are attacked | A published idea used by several open-source engines; we have not established who first published it. Our table layout, encoding and update are our own. | **Keep.** Credited in `CREDITS.md`. |
| 3b | History "gravity" update (bounded, self-correcting increments) | Published idea, standard form. | **Keep.** Credited. Moving the bound (15000 vs 16384) measured the same. |
| 3c | History bonus, malus, decay, and how search reads history | Our own design and values (SPSA-tuned). | **Keep.** |
| 3d | Singular extension: margin, minimum depth, TT-depth requirement, verification depth, multi-cut, negative extension | Textbook technique (Anantharaman, Campbell and Hsu; multi-cut by Björnsson and Marsland). The full set of values matched one public engine's block of about 2020; each value alone is a natural choice. | **Closed: every value now comes from our own SPSA or measurement.** The margin and minimum depth are tuned by our own SPSA (480 iterations at 50k nodes: minimum depth moved from 8 to 7; the margin stayed at 2 cp per ply). The other four were made tunables (`SeTtDepthSlack`, `SeVerifyDepthOffset`, `SeMultiCutBlend16`; 6 Dec) and measured one at a time in our own grid (50k nodes, 1,200 games per value, one value changed): TT-depth slack 2/4 vs 3: -2.0/+1.2 (flat, 3 kept); verification offset 0/2 vs 1: -13.6/+5.8, so the verification search is now one ply shallower, `(depth-2)/2` (STC +5.55 [+1.76, +9.34], 8,640 games, 7 Dec); multi-cut blend 8/16 vs 0: +0.9/+0.6 (flat, 0 kept); negative extension 0/2 vs 1 ply: -12.2/+2.9 (1 kept; 2 is within noise). |
| B3 | Quiet/capture SEE pruning margins | Standard form; values are tunables. | **Keep.** SPSA-tuned (now 19 and 96). |

## Changes merged since 6 Dec 2026

Each engine change below passed the merge queue (`docs/development.md`); results are from
`log.jsonl` on the `queue-state` branch. STC and non-regression tests are 10+0.1, LTC 60+0.6, net gates
5+0.05; Elo with 95% intervals.
"Speedup" means bench- and eval-identical, accepted without games.

| # | Item (commits) | What it is | How the values were reached | Status |
|---|---|---|---|---|
| 4a | SPSA stages 2a, 2b and 3 (`e5e2dd3`, `ca8f550`, `067f815`, `56e7ca8`; 6 Dec) | New tunables for parts our per-node diagnosis found weak: razoring margins split from move futility, an eval margin for null-move pruning, a fractional "not improving" LMR term. New values for the LMR table and adjustments, move futility, razoring and NMP. | Our own SPSA runs at fixed nodes (long runs). The new tunables started at bench-identical defaults (razor 114/220, NMP margin 0); SPSA moved them (razor 117/226, NMP 7, move futility 78). Merged on LTC: +4.43 [+0.94, +7.91], 9,576 games. | **Keep** (our tuning). |
| 4b | Singular extension values (`d857cef`, `81d45b8`; 6-7 Dec) | See item 3d. | Our own grid, one value at a time. | **Closed** (3d). |
| 4c | TT age weight 10 (`fec8a61`; 7 Dec) | See item 2a. | Our own Elo grid. | **Closed** (2a). |
| 4d | Fixes: GUI-sent `movestogo` honoured, capped at 80 (`fa17b5f`); no aspiration window before a Lazy SMP helper has a score (`bfbe9fd`); quiescence TT cutoffs respect the upcoming-repetition draw floor (`40dc25a`); all 6 Dec | Bug fixes found by our own audit and tests; each has a regression test. | The movestogo cap of 80 is a sanity bound we chose; no other constants. | **Keep.** |
| 4e | Search coupling step 1 (`c34be71`; 10 Dec) | The remaining hard-coded search numbers became tunables so SPSA can reach them: futility/SEE/ProbCut/IIR depth limits, aspiration widening, the time-management score-drop margin, correction-history weights and limits, capture-history divisors, history update percentages. | Defaults are the code's earlier values (bench-identical). Several have since been moved by our SPSA (4g, and the margins/history groups to follow). The rest still have their original values, which were set when each feature was written here; they were not measured one by one: `FutilityMaxDepth` 8, `SeeQuietMaxDepth` 8, `SeeCaptureMaxDepth` 6, `ProbcutMinDepth` 5, `IirMinDepth` 4, `AspirationWidenMul` 2, `ScoreDropMargin` 40, `ScoreDropExtendPct` 125, `CaptureHistoryDiv` 8, `CaptureHistorySeeDiv` 64. These are small depth limits and divisors; the 4 Dec review did not list them one by one. | **Keep**; open to SPSA (queued groups). |
| 4f | Search coupling step 1b (`c5c0a69`; 11 Dec) | One quiet-history signal (main + continuation history) now feeds late-move pruning, move futility and the quiet SEE prune, and makes the LMR history adjustment continuous instead of a yes/no step. | Our own design. The LMR offset and slope (288 and 1024 per 16384) come from our own least-squares fit of the old step on the history value over 935k reduced quiet moves at bench depth 15; the three pruning multipliers start at 0 (off) and are set by our SPSA. Merged on STC +2.64 [+0.64, +4.65], 31,680 games; the LTC check ended without a decision (+1.2 [-2.25, +4.65], 9,576 games), so the merge stands. | **Keep** (our design and fit). |
| 4g | Tuned stack 1 (`f5e7385`; 11 Dec) | New defaults for the LMR group and the correction-history group. | Two local SPSA runs of ours at 50k nodes (LMR: 45 rounds x 4 shards x 40 iterations; correction history: 50 rounds). Largest moves: `LmrNotImproving1024` 295 -> 192, `LmrTableBase` 500 -> 448, `CorrBonusDepthDiv` 8 -> 6, `CorrWeightPawn` 64 -> 57, `CorrWeightMinor` 40 -> 47. STC +5.15 [+1.38, +8.91], 8,640 games. | **Keep** (our tuning). |
| 4h | Correction history (`3ca098d`, 13 Nov; weights tuned in 4g) | Tables that learn how far the static eval misses the search result for a pawn structure, the non-pawn pieces of each side, minor pieces and the previous move, and correct the eval by a weighted sum. A publicly described technique used by several open-source engines (we have not established who first published it). | Our structure (which slices, gravity-bounded entries, when to update). The first weights (64/56/56/40 + 40 per 1024) and the depth/8 bonus were set when it was written, not measured; our SPSA has since moved them to 57/48/48/47 + 39, limit 1029, depth/6. Whether the first values matched another engine was not checked; the current ones come from our tuning. Merged 13 Nov at +12.8 [+6.9, +18.6]. | **Keep.** Credited in `CREDITS.md`. |
| 4i | Feature-transformer storage `FtStore` (`32170b1` ... `943bef0`; 10-11 Dec) | NNUE inference: nets whose first-layer weights fit in 8 bits (or are multiples of 4 that fit after dividing) are stored and summed in 8 bits, which halves the memory the hot loop reads. Exact: such a net evaluates bit-identically to its 16-bit load. | Our own code and kernels; no tuned constants. The current net does not fit and keeps 16-bit rows. Merged as non-regression (-1.27 [-3.86, +1.31], 15,552 games) and as a speedup. | **Keep.** |
| 4j | Nets gen 15 (`18c3fc5`, 6 Dec) and gen 18 (`53adb5b`, 10 Dec; on main) | Networks trained by our trainers on our own self-play plus Lc0 test80 data (see 4k). | Our training recipe: gen 15 = gen 14c's recipe for 8 epochs on 3x the T80 positions (net gate +12.93 [+4.77, +21.11], 2,016 games); gen 18 = gen 15's recipe with our trainer's WDL-skip 4 option (STC +6.03 [+1.48, +10.59], 6,336 games). Gens 16, 17 and 21 and an 8-bit-storage variant of gen 18 failed their gates and were not merged. | **Keep.** |
| 4k | Lc0 test80 training data (from gen 14, 5 Dec) | Positions from the Leela Chess Zero test80 run (2024), via public binpacks, mixed with our own self-play. | The data is used as published. It is under the Open Database License 1.0 (contents under the Database Contents License 1.0); the embedded net is a Produced Work, with the required notice in `CREDITS.md` and the README. The March 2024 month is held out for validation and never trained on. | **Keep**; notice in place. |

## Clean-room rewrites that lost

Before this review we tried replacing the TT, the quiet history and the singular extension with versions
written from a behaviour specification alone. All three lost in testing (TT -7.9 Elo at long time control;
history -15.1 and -10.8 at short time control; SE lost at long time control). The review found why:

- **TT:** the rewrite replaced the soft age penalty with a hard "evict anything older" rule, which throws away
  deep entries from the previous move's search. Our later retune kept the soft penalty and changed only
  its size (it then lost a non-regression test; see 2a).
- **History:** a bonus 2-3x too small at depths 1-3, an additive shared table that blurred the sign the search
  reads, and a narrower "attacked" test. The current design is what a clean writer arrives at once those are
  fixed, so it is kept.
- **SE:** the rewrite changed how often extensions fire (17% of eligible nodes vs 7%) and allowed unbounded
  chains; the retune keeps the shape and changes values one at a time.

## Other components

Upcoming-repetition detection (`src/cycle.rs`) and the Syzygy prober (`src/syzygy.rs`) are clean-room
implementations from public descriptions; how each was established is in their headers and
`docs/syzygy-format.md`. The NNUE architecture, trainers and data pipeline are our own; training data
sources and licences are in `CREDITS.md`.

## How to report a problem

If you think something here is wrong or missing, please open an issue with the file and line.
