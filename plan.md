# Rustduck roadmap

Rustduck (called rustfish until 12 December 2026) is a no-dependency Rust chess engine. This file is the
current roadmap: where the engine stands, what is running, what comes next and the known problems. It is
kept short on purpose. The full dated working log up to 12 December 2026 (every result, decision and
incident, verbatim) is in [`docs/archive/plan-log-2026-12-12.md`](docs/archive/plan-log-2026-12-12.md).

How changes are tested and merged: [`docs/development.md`](docs/development.md). Net experiments:
[`docs/nnue-experiments.md`](docs/nnue-experiments.md). Raw results: `tests/*.jsonl`, `net/chain.json` and the
`queue-state` branch. Live state (current test, queue, results, strength chart) is on the dashboard,
**https://rustduck-dash.dev.duk.im**. Update this file whenever work starts, lands or is closed; add dated
detail to a new log file under `docs/archive/` rather than growing this one.

_Last updated: 2026-12-12 21:00 (UK)._

## Status

| | |
|---|---|
| Strength | **3677** (self-tested, CCRL Blitz scale; not an official CCRL rating). Our own ladder of 2026-12-12: 440 games at 120+1 against 11 engines with published CCRL Blitz ratings (3487 to 3773), fitted to that scale; 95% interval 3662-3692; main `ecd68ce`; time control scaled to CCRL's reference machine. Rustduck has not been tested or listed by CCRL. History in `tests/ladder-log.jsonl`. |
| Targets | Places on the CCRL Blitz single-CPU list, compared with our self-tested CCRL-scale number (`scripts/ccrl-targets.json`): 3400 (reached 6 Nov), top 100 = 3506 (reached 13 Nov), **next 3700**, long term top 10 = 3751. |
| Net | H1536 on the gen 18 recipe (merged 12 Dec, STC +11.9, LTC +33.3): (768 inputs x 16 mirrored king buckets -> 1536) x 2 -> pairwise head -> 8 output buckets. Trained on our own self-play plus Leela Chess Zero test80 data (ODbL; see `CREDITS.md`). |
| Search | PVS alpha-beta with aspiration windows, TT, null move, reverse futility, futility, LMP, LMR, ProbCut, singular extensions, IIR, SEE, history tables (quiet, capture, continuation, correction), cycle detection, Syzygy probing, Lazy SMP. Tunables SPSA-tuned in stacks (latest 3a and 3b, 12 Dec). |
| Against Clover 9.1 (benchmark only) | 12 Dec on CI: -45.9 [-60.3, -31.6] at 200k nodes each (was -94.8 on 11 Dec, -115 on 4 Dec); -93.4 [-107.2, -80.0] at 10+0.1. At equal time the gap splits roughly evenly between speed (Clover searches ~1.67x more nodes per second) and search efficiency (we need ~1.68x the nodes to reach the same depth). Static eval alone is level or better on neutral positions. |
| Compute | GitHub Actions plays every test game and the ladders; one desktop (Ryzen 9600X, GTX 1080 Ti) runs training and local tuning; a laptop is used occasionally. GPU time is not free: a net job runs only with a stated expected gain. |

## Release: Rustduck 1.0 (Sunday 13 December 2026)

Owner decision 11 Dec: first public release this weekend, at whatever strength main reaches.

- [x] Rename to Rustduck (crate, binary, UCI id, repository `dukky/rustduck`, docs, scripts; 12 Dec).
- [x] Tuning options hidden in default builds (`--features tune` shows them).
- [x] Public-facing cleanup: README, this roadmap, dashboard (new URL https://rustduck-dash.dev.duk.im).
- [ ] Last release-candidate tests decided (H1536 i8x4 net STC at the front of the queue; CI reserved for release candidates).
- [ ] Code freeze Sun ~12:00 (queue paused after the last decided test).
- [ ] Release-candidate ladder on CI (~1 h 05 min): queued at the front for tonight, right after the i8x4 STC, on main as it then stands (time management `TmBasePct` 107, Hash 256 default, i8x4 if it merges); its self-tested CCRL-scale number is the published one. Tuned stack 3c held until after the release, so nothing else changes main before the freeze.
- [ ] Merge `release-docs` (provenance review refresh, `docs/release-notes-1.0.md`): add everything merged since 11 Dec to the provenance review (H1536, stacks 3a/3b, FtStore i10, 512-bit head L1, 32 MB eval cache, plus i8x4 if it merges), fill in the ladder number and the bench signature, label strength as self-tested CCRL-scale (not an official CCRL rating), `Cargo.toml` version 1.0.0.
- [ ] Tag; `release.yml` builds the binaries (dry run 12 Dec 17:00, run 49001334013: all 7 builds pass UCI/perft/bench; a v4 build is only +0.5 to +2.5% over v3 on 6 AVX-512 runners (median ~+0.7%), so no v4 download).
- [ ] Testers section in README + release notes: ratings measured single-threaded (Threads=1); Lazy SMP up to 32 threads (4T +80 vs 1T, self-play STC; 8T unmeasured); Hash up to 2048 MB (checked 12 Dec: 2048 MB allocates in 0.1-0.5 s, clears in ~0.1 s; Hash 256 vs 64 match on the desktop); x86-64-v3 for CPUs since 2013, v2 fallback (SIMD is picked at run time either way); Windows large pages not used yet.
- [x] Lichess bot redeployed 12 Dec 17:12: main ec6f51d + the Black book fix (bot-only branch `bot-deploy-1212`, never on main). Redeploy again on the 1.0 tag.
- Measured 12 Dec (desktop, self-play): Hash 256 vs 64 at 30+0.3 -13 +-17 (320 games): no difference, nothing breaks at large sizes. 8 threads vs 1 at 5+0.05 (40 games each, quick look): Rustduck +179 +-38, Clover 9.1 +127 +-40 (its CCRL 8CPU entry is +45 over 1CPU; engines near 3677 gain a median +42 on CCRL, IQR 36-52). Estimate for a CCRL 8CPU entry: about +45 to +65 (~3720-3740). Longer runs (2 h each at 10+0.1) to do when the desktop is free.
- 1.0.1 candidates: Windows large pages (try VirtualAlloc MEM_LARGE_PAGES, fall back silently; Linux huge pages measured +4-6% NPS), i8x4 net if it misses the freeze.
- Open owner decisions: the Lichess bot's Dokku app name (`rustfish-bot`, server-side only; the Lichess account is already `rustduck`); when to drop the old dashboard URL alias.

## Running now (12 Dec evening)

| Resource | Doing | Next |
|---|---|---|
| CI | `nnue-h1536-i8x4` STC (QAT net on the i8x4 grid, +9.6% NPS on Zen 5, val +0.03%) | release-candidate ladder on main (front), then LTC verifies of tuned stacks 3a and 3b; stack 3c after the release |
| Desktop GPU | idle by policy | post-release only with a stated expected gain |
| Desktop CPU | Clover loss pipeline and local screens as needed | post-release search screens (200k nodes, 2000 games, pass >= +8, then STC) |
| Laptop | owner's machine; used only when the owner says so | - |

## Results of 11-12 December (compact; details in the archive log)

- **Merged:** time management base allocation x1.07 (`TmBasePct`, LTC +5.5 [1.4, 9.5], 6120 games), Hash default 64 -> 256 MB (CCRL's default; bench identical), g18 net (STC +6.0), search coupling history (+2.6 STC, LTC +1.2 inconclusive, kept), tuned stack 1 (+5.2), H1536 net (STC +11.9, LTC +33.3), tuned stack 3a (+4.8), tuned stack 3b (+2.6), i8 FT storage path (non-regression), FtStore i10 (exact, Zen 5), 512-bit VNNI head L1 (exact, +3.9% Zen 5), eval cache 8 -> 32 MB (exact).
- **Ladders (self-tested CCRL-scale):** 11 Dec 3663 [3648, 3678] (first ladder with the time control scaled to CCRL's reference machine; new baseline); 12 Dec 3677 [3662, 3692] with H1536.
- **Rejected or closed:** tuned stack 2 (STC -3.7); g21 net (12 epochs; +2.6, not passed); g17 net (+0.5); i8x4-rounded g18 (-6.4: rounding costs at H1024); FT clip for i8 (costs ~1% val); `bot-time-fix` (low-clock caps cost strength; redesign later).
- **Research closed under pre-set kill criteria:** H512 distillation (no faster than H1024 in the engine); learned LMR safety rule (1.7% precision); learned time management (+2.8% vs a 10% bar); eval-uncertainty-scaled margins (error only weakly predictable, Spearman ~0.3); drift-position suite as a screen (does not predict SPRT results; kept as a diagnostic). Lesson repeated: fixed-node move-choice screens cannot resolve small search changes; games are the screen.
- **Diagnosis:** node map: the gap to Clover is a fixed ~2x node cost in the shallow tree (depth <= 8), not deep branching; Elo per node doubling is the same for both engines. Clover-loss analysis: 86% of decisive mistakes are positional, ~80% in the opening or early middlegame; ablations point at futility, LMP and LMR for late quiets. Rule of thumb: +10% NPS ~ +9 Elo against peers.
- **Data efficiency:** loss-based data selection A/B: selected arms are worse on validation (+1%); CI SPRTs deferred until after the release.

## Next: post-release search order

Screen each at 200k nodes (2000 games, with a dummy control arm where the measurement is fixed-node), pass >= +8,
then STC [0, 3] and an LTC verify.

1. History-aware futility and LMP for top-history quiets (`FutilityHistMul`, `LmpHistMul16`; stack 2 set them and failed, so screen fresh).
2. Late-quiet pruning at depth 1-3 and LMP up to depth 5-6 with growing limits.
3. Less reduction for moves 2-4 at PV nodes near the root, and for moves that scored close to best in the last iteration (the root under-searches the second-best quiet).
4. Qsearch delta pruning in eval units (the first `qs-futility` screen used SEE-table piece values, smaller than the net's scale).
5. Aspiration window sizing and shallower fail-high re-searches; null-move margin at expected all-nodes.
6. Count each node once (`node-count-once`, bench-only; merge as a non-regression when no fixed-node SPSA is running).
7. Speed: H1536 inference is ~47% of time; remaining exact x86 gains are small. Re-run Clover at 60+0.6 to see how the gap scales with time.

## Short, medium and long term

- **Short term (to 3700 self-tested CCRL-scale):** release 1.0; then the search order above. Each search merge should be checked at LTC, since STC self-play gains have transferred to the ladder at well under face value.
- **Medium term (owner, 11 Dec): one novel edge rather than data scale.** Programme: a selectivity overhaul aimed at the shallow-tree overhead (node map, Clover-loss positions as diagnostics). The eval-uncertainty core was tested and is small in its first form; revisit only with a new signal.
- **Nets:** recipe science before bigger nets (owner, 7 Dec). Bigger or longer runs on the current recipe have stopped paying except H1536 (which pays at long time controls). Candidates: loss-based data selection (CI SPRTs), i8x4 grid nets via QAT, better ordering of near-equal positions. Every finished net goes through the CI net gate or STC; validation loss has misranked nets three times.
- **Long term:** CCRL Blitz top 10 (3751). Multi-thread strength (CCRL 4-CPU list) once single-thread work slows. Background in [`docs/long-term-plan.md`](docs/long-term-plan.md).

## Known problems

- **Self-play vs ladder:** STC self-play gains have shown at roughly 0.3-0.5x on the ladder. Weight LTC results over STC.
- **Anchors near the top:** the ladder's anchors reach 3773; add stronger anchors before the ladder passes ~3720.
- **Validation set:** `val-current.bin` still points at the November set; make a fresh held-out set before the next net is judged on validation loss (`docs/nnue-experiments.md`, "Validation sets").
- **Fixed-node tests count nodes twice** at the negamax-to-qsearch handover (~16% of counted nodes) until `node-count-once` merges; fixed-node budgets and peer comparisons are skewed by that much.
- **Time management** is tested at 60+0.6 and 10+0.1; CCRL also plays 40/15.
- **Lazy SMP** is merged (+80 at 4 threads vs 1, STC) but not tuned for strength at 4 threads.
- **Bot merges skip `ci.yml`**; the merge queue runs the same checks itself.
- **Desktop disk:** keep >= 20 GB free; finished experiment data goes to archive drives.

## Process

`main` only moves through an SPRT against the current `main` (merge queue, pentanomial LLR, pinned SHAs);
absolute strength comes from our CCRL anchor ladder logged by CI. Rules that came out of the log:

- Net experiments follow `docs/nnue-experiments.md`: one variable, every run logged including failures.
- No strategic pivot on a sample that cannot support it. One confounded run is a hypothesis, not a verdict.
- Every ladder anchor's score is sanity-checked against its neighbours.
- README.md's strength line is updated with every ladder, in the same commit as this file's Status row.
- Other engines are benchmarks and sources of broad ideas only; no code, formulas or constants are ported. Provenance: [`docs/provenance-review.md`](docs/provenance-review.md), [`CREDITS.md`](CREDITS.md).

## Process audit (planned items and their triggers)

Planned work that slipped in the past is kept here with a trigger, and re-checked at every milestone.

| Item | Origin | State | Trigger |
|---|---|---|---|
| More king buckets (16 mirrored) | 26 Nov | done (gen 13 shape) | - |
| Wider head L1 (32) | 26 Nov | done (gen 13 shape) | - |
| Threat inputs | 12 Nov | closed 4 Dec: the loss gain equals gen 8's at -22% NPS | reopen if int8 threat rows cut the cost |
| Clover per-node gauge | owner cadence 21 Nov | last 12 Dec: -45.9 at 200k nodes | after every net merge and every ~3 search merges |
| `history-bonus-linear` 224*d | 20 Nov | rejected 5 Dec (+0.2 at the cap) | - |
| Quiet SEE prune margin 20*d^2 | provenance audit 26 Nov | not run | with the post-release pruning work |
| `lmr-protect-linear-r2` LTC | 25 Nov | deferred (STC -2.2; needs re-plumbing into fractional LMR) | only if CI is idle |
| Endgame eval scaling (`Rule50Div`) | 27 Nov | merged at LTC +6.2 | add `Rule50Div` to a future SPSA group |
| Lazy SMP | 20 Nov | merged 27 Nov | 4-thread tuning when the 4-CPU list matters |
| More than 16 king buckets | 27 Nov | untested | a cheap reduced-scale arm if the data grows |
| H1536 i8x4 (QAT) net | 12 Dec | STC running | release candidate |
| 512-bit head L1 and FtStore i10 | 12 Dec | merged | - |
| Loss-based data selection CI SPRTs | 12 Dec | deferred | after the release |
| Fresh validation set | 10 Dec | not done | before the next net is judged on val |
| Bot time-management redesign | 10 Dec | not started | cap only genuine overspends; after the release |
