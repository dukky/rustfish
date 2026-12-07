# Breakthrough probes — 7 December 2026

**Status:** research only. Nothing here is queued for main, and no strength claim is made. This branch is for the next coordinating session to inspect.

**Author:** external research session, no Claude agents (weekly limit exhausted).

---

## 1. The policy-order idea is already closed

`docs/policy-order-v0.md` on `main` records the result:

- perfect quiet ordering saves 12.8% of fixed-depth nodes;
- a realistic 60–80% scorer saves 2–6%;
- the cheapest useful MLP costs 4.3–5.4% NPS as integrated (3.1% plumbing alone);
- even a perfect quiet scorer is only +5–8 Elo; a realistic one is 0 to +3.

The LMR-protection oracle bound was −30% nodes at equal quality, but the real linear scorer got −21%/+3.2 cp versus plain aggressive LMR at −31%/+5.6 cp — about a 1 cp edge, inside noise.

**Conclusion:** do not re-run a hot-path policy network. The cost/precision envelope is measured and closed.

---

## 2. Search-coupling scaffold

Branch: `research/search-coupling-proto` (this branch).

What it adds, all **off by default** and bench-neutral:

- `see_history_div`: quiet history shifts the quiet SEE-prune threshold;
- `futility_history_div`: quiet history shifts the per-move futility margin;
- `lmp_history_div`: quiet history adjusts the late-move-pruning limit;
- `lmr_history_div`: continuous quiet-history term in LMR (replaces the flat step when enabled).

Defaults are zero. The code compiles, 76 tests pass, and `bench` is **236971**, identical to `main` at `792b77f`.

A separate candidate build with `see_history_div = 64` (one term only) had `bench` **222186** (−6.2% nodes at the bench depth). It played a 62-game fixed-node screen (50k nodes, Clover-miss tactical suite):

- score 50.0%, Elo 0.00 ± 34.85, 77% draws;
- no signal, and the suite is tactical/blunder-heavy — not a representative strength test.

**Conclusion:** the scaffold is safe and ready for a proper screen. The single-term fixed-node result is **inconclusive**, not evidence for or against the idea. The other terms were not tested.

Next measurement should use the 962-position suite or a representative opening set, not the Clover-miss tactical set, and should test one divisor at a time. Acceptance remains CI LTC.

---

## 3. H256 / H512 CPU net feasibility

Measured on the 2-core, 3.7 GB gateway host with the std CPU trainer, 55.1M-position `.rfp`, 8 output buckets, kb16m, pairwise head, 50 batches (819k positions), 2 threads:

| shape | positions/s | RSS | 55M positions / epoch |
|---|---:|---:|---:|
| H256 | 17,801 | 702 MB | ~51 min |
| H512 | 10,711 | 819 MB | ~86 min |
| H1024 | — | — | OOM-killed at ~901 MB RSS (signal 9); not viable on this host |

These are **feasibility numbers**, not training results: no validation set was used, and the loss values are meaningless without one.

What they imply:

- H256/H512 are trainable on CPU in hours, not days, at these shapes.
- H1024 on this 3.7 GB no-swap host is not safe; use the desktop or a smaller sub-batch.
- A proper H512 experiment needs a held-out validation set and an engine shape branch; the current engine is H1024.
- The question to answer is **equal-time strength**, not validation loss: smaller H may win on NPS and lose on eval. A net-gate and STC are required before any merge.

The H1024 OOM also took the Hermes gateway down with it; do not run large trainer shapes on the gateway host.

---

## 4. Distillation ideas

**Tablebase distillation — worth a side bet.** A small net trained on sampled 6-piece Syzygy positions could provide WDL/DTZ guidance where exact files are unavailable (or compress the 6-piece store). Use exact TBs for decisions when present; the net is a fallback/ordering signal. Expected +5–15, not a step change. Precedent exists (NeuralBases and older TB-net work).

**Opening-book distillation — not a strength lever.** A book is already a compressed lookup; a neural policy at the root adds no NPS cost and little Elo. Useful for variety/anti-book play, not for 3750→Stockfish. Data provenance is an additional cost.

**Large-to-small distillation — T80 is already data-level distillation.** Lc0 is the large teacher; our net learns scalar eval/results, not logits or policy. True model distillation would require a Rustfish teacher (e.g. H1536) and soft-target training of an H1024 student; that is a separate, modest experiment (likely +5–15), not what T80 does.

---

## 5. Using near-unlimited agent time

Agent time should shift the bottleneck from **coding** to **screening**, not replace evidence.

A workable model:

1. **Agents generate candidates and behavioural specs**, one branch per mechanism, with bench and unit tests.
2. **Local fixed-node / regret / oracle screens** kill gross losers cheaply; these are triage only.
3. **Only survivors reach CI** (STC fast lane, then LTC). Do not let agents queue branches.
4. **Stack small positives** and test the stack at LTC once, rather than litigating ±2 one at a time.
5. **Use agent time for bench-identical speedups and correctness bugs**: those need no SPRT (speedup lane) and are the best Elo per CI hour.
6. **Use agents to improve the measurement pipeline** — paired openings, variance reduction, adaptive sampling, better fire-rate counters. This is the highest-leverage use when CI is the binding resource.

The policy-order experiment is the cautionary tale: agent time produced a working prototype, but the cost gate killed it. More agents would not have changed that.

---

## 6. Next actions

- Finish the two Clover peer matches; compare fixed-node vs fixed-time. The fixed-node run is the useful one for node economy.
- Run the coupling scaffold on a representative suite, one term at a time, with a fixed-node screen and then CI LTC.
- On the desktop, train an H512 net with a held-out val set and compare at equal time; do not use H1024 on the gateway host.
- Keep the search coupling, net recipe, and release work as the main line. These probes are side branches.
