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

## 2b. Clover peer match, fixed nodes (result)

`peer-match` on `main` vs Clover 9.1 at **200k nodes**, 792 games, 6 shards:

- **−94.85 Elo** [−109.06, −80.94], pentanomial `[24, 203, 131, 36, 2]`.
- Previous gauge: −115; the engine has gained roughly 20 Elo at fixed nodes since then.
- NPS/nodes-to-depth on the same runner: rustfish **1.79M NPS**, Clover **2.02M**; to depth 12 rustfish used **4.38M nodes / 2.44 s**, Clover **2.25M / 1.11 s**.
- So at fixed nodes the deficit is now ~95, and at fixed time Clover is also faster and needs fewer nodes. The fixed-time match is still queued.

This does not change the coupling conclusion: the remaining gap is node economy and search quality, not a single missing switch.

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

Historical equal-time evidence (from the net experiments):

- H512 vs H1024 **without a head**: **−17.3 STC / −36.9 fixed nodes**. H512 is close but not equal.
- The earlier **dense-head** experiments (before the current pairwise H1 32 head was working) gave H512+head **−69.1 STC / +24.8 fixed nodes**, and H1024+head **−79.2 STC / +25.4 fixed nodes**. Those were not the current pairwise head; the head's eval gain was real, but its NPS cost dominated at that stage.
- The current **pairwise head H1 32 is on main** (gen 13 onward): head L1 32 was +15.9 at 200k nodes versus the control, and kb16m added +5.8; both are in the current H1024 net. It is not an experiment to add.
- H1536: **+32 at equal nodes, 0 at 10+0.1** — extra capacity did not survive real clocks.

So a “really fast H256” is not expected to match H1024 at equal nodes; it can only match at equal **time**, and the historical H512 result says the speed gain is not enough by itself. H512 is the plausible distillation target; H256 is a capacity probe. We do not have an H512 + current pairwise-head measurement; do not quote the old dense-head number as if it were one.

Arithmetic for the CPU/GPU question: H256 is **1/4** of H1024's width, H512 is **1/2**. If the 9600X is 1/3 of the 1080 Ti for the same net, H256 on CPU is about **1/12** of H1024 on GPU, not 1/24; H512 is 1/6. The measured 2-core gateway trainer is far slower than that (H256 ~18k pos/s; the 1080 Ti runs the full H1024 recipe at ~1.6M pos/s), so measure on the 9600X before using any ratio. Full-pool training on CPU is still days-to-weeks; use CPU for short probes and the desktop GPU for a real recipe.

### Teacher-eval distillation smoke test

A first pipeline test, not a strength result:

- Teacher: current H1024 `net/nnue.bin`.
- Data: 4,999 three-to-five-piece endgame FENs from `tests/data/syzygy_oracle.txt`, split 4,500 train / 499 val.
- Student: H256, 8 output buckets, kb16m, pairwise head, trained from scratch for 5 epochs on teacher eval labels only (`lambda=0`).
- Val loss fell 0.1656 → 0.0802; but `scalecheck` on the held-out set gave **slope 3.17, r 0.725**, mean teacher score 1,389 cp versus mean student eval 394 cp.

The pipeline works; the sample is far too small and the student underfits the teacher scale. It is not evidence for or against distillation. The next step is a real teacher relabel of a large sample (desktop GPU), an H512 student, and an equal-time gate — not a claim from this smoke test.

---

## 4. Distillation ideas

**Tablebase distillation — worth a side bet.** A small net trained on sampled 6-piece Syzygy positions could provide WDL/DTZ guidance where exact files are unavailable (or compress the 6-piece store). Use exact TBs for decisions when present; the net is a fallback/ordering signal. Expected +5–15, not a step change. Precedent exists (NeuralBases and older TB-net work).

**Opening-book distillation — not a strength lever.** A book is already a compressed lookup; a neural policy at the root adds no NPS cost and little Elo. Useful for variety/anti-book play, not for 3750→Stockfish. Data provenance is an additional cost.

**Large-to-small distillation — T80 is already data-level distillation.** Lc0 is the large teacher; our net learns scalar eval/results, not logits or policy. True model distillation would require a Rustfish teacher (e.g. H1536) and soft-target training of an H1024 student; that is a separate, modest experiment (likely +5–15), not what T80 does.

### Is an endgame net "cheating"?

No, not in the normal engine sense. A net trained on sampled tablebase positions is a **learned endgame evaluator**, not a tablebase: it can be wrong, and it is used as a prior/eval term rather than a proof. That is the same category as training on any public game data, and it is legitimate provided:

- the event does not forbid **runtime** tablebase access and the engine does not secretly call TB files when they are absent;
- the training data's licence is acceptable;
- it is not presented as exact WDL/DTZ.

It becomes a problem only if an event bans TB-derived knowledge (rare), or if the "net" is really a compressed lookup of the exact positions being tested. For CCRL-style engine rating, this is distillation, not cheating. Check the specific bot/event rules before shipping.

A sensible design is a small **endgame/phase net** used as a fallback or ordering signal when exact TBs are unavailable; exact TBs remain authoritative when present. Expected +5–15, not a step change.

### Hash-limited operation

The same idea is more interesting when the hash table is small. Endgames are where deep search and TT pressure are worst, so an endgame net buys knowledge that does not depend on TT capacity. Two cheap, testable directions:

- **Depth-gated TT admission:** the node-sink data shows 74% of nodes are depth 1–2 and TT moves are used at only 1–4% of nodes. Do not let shallow nodes evict deep entries; test at Hash 16/64/256. This is a bench/speed experiment first, then a low-hash match.
- **Phase-aware eval:** use the endgame net only below a material/phase threshold, so normal middlegame eval and NPS are untouched. Measure the gain at Hash 16/64/256; if it only helps at tiny hash, it is still relevant to the 1CPU bot but not a CCRL story.

Do not build a learned TT replacement policy yet: the hot-path cost is likely to repeat the policy-order failure. Start with admission rules and phase gating.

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
