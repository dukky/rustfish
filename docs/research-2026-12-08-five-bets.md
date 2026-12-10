# Five bets for the main agent — 8 December 2026

Status: handoff notes from the low-compute research session. Everything here uses our own measurements and public/CPW-level ideas. None is a strength claim.

The main agent has roughly 100× the compute. The point of this note is to make the expensive experiments cheap to start and easy to kill.

---

## 0. Can the policy net be made to work?

The existing measurement is not "policy nets are useless"; it is "a 4–7% NPS move scorer cannot pay for a 2–6% node saving." A cheaper deployment changes the arithmetic:

- **Rare-node reduction policy, not ordering.** The LMR oracle found that protecting the oracle-best move where LMR reduces it saved ~30% of nodes at equal quality; the oracle-best move is among reduced moves only ~0.5% of the time. Put the classifier only on reduced moves, or only on CUT nodes where the first move failed. The cost budget becomes <1% NPS, and the target becomes "is this reduced quiet the best move?" not "order every quiet."
- **Compiled rules, not an MLP.** Train a shallow decision tree / lookup table on the same labels using only existing signals: history, capture history, SEE, child eval, TT bound, killer/counter, check, move number. Compile it to branchless Rust. If it reproduces 50–80% of the oracle protection at negligible cost, it can win; if it needs a float MLP on every move, it is the same failed trade.
- **Call it once per node, not once per move.** A node-level classifier ("is the current LMR reduction safe?") is cheaper than scoring every quiet. The available oracle data can label the reduced move directly.
- **Kill rule:** if the integrated cost is above 1% NPS or the equal-quality node saving is below 2%, stop. Do not return to full MovePicker scoring.

The old Gate A/B doc remains the reference for why the full scorer failed; this is the salvage path, not a re-run.

---

## 1. Endgame tablebase distillation

**Idea:** train a phase-gated endgame evaluator from sampled Syzygy WDL/DTZ, use it only when exact tablebases are absent. Exact TB remains authoritative when present.

Why it is credible: endgames are where deep search and TT pressure are worst, and the labels are exact. Precedent exists in NeuralBases and older TB→net work. Expected +5–15, not a step change.

Pilot:

1. Use the 3-4-5 Syzygy files (`scripts/fetch_syzygy.py`, ~945 MB; a 4-piece subset already exists in the fastchess test data).
2. Generate legal positions from the TB material signatures; sample 10M–100M, with WDL/DTZ labels.
3. Train a small endgame net (H256/H512) or add a WDL head to the current net; gate it by material/phase so middlegame NPS is untouched.
4. Test low-material positions, then games where TB files are unavailable. Exact TB stays the fallback.

Kill: no gain on the low-material suite, or a regression when the phase gate misclassifies.

---

## 2. Depth-gated TT admission

**Idea:** stop shallow nodes polluting the table. The node-sink data already shows 74% of nodes are depth 1–2 and TT moves are used at only 1–4% of nodes.

Prototype:

- Skip storing entries below a configurable depth (start at 2), while always preserving a same-key deeper entry.
- Test at Hash 16/64/256; the effect should grow as the table shrinks.
- Run bench and equal-time games; if it is only a low-hash effect, it is still relevant to the 1CPU bot but not a CCRL story.

Kill: bench-neutral but no equal-time gain, or any time-loss/regression.

---

## 3. Deep-search self-distillation

**Idea:** use the existing relabel tool, but make the teacher a **deeper search**, not the current net. Label positions with 10–20× more nodes, then train an H768/H1024 student on the soft scores.

Why: the 500k H512 experiment used the current net as teacher and was sample-limited; a deeper-search teacher provides better labels and can improve the student's evaluation without new data.

Pilot:

- 10M–100M positions, teacher at high nodes, student H768/H1024.
- Mix teacher eval with WDL; gate at equal time.
- This is the only distillation variant with a plausible path to beating the current net, because the teacher is stronger than the student.

Kill: student cannot beat a same-size control trained on the original labels.

---

## 4. Cheap learned pruning safety / “free policy”

**Idea:** instead of a policy net, learn a tiny **safety table** for existing pruning decisions. The tree audit showed the expensive cases are the late cutters; most are killers/counters, and the rest are hard quiets.

Prototype:

- Log features at pruning/reduction decisions from deep-search traces: history, capture history, SEE, child eval, TT bound, check, move number.
- Fit a logistic model or a shallow tree to predict "would this prune/reduction have been wrong?"
- Compile the result into a few if-rules or a small lookup table; no float inference in the hot loop.
- Start with LMR protection and quiet SEE pruning; do not touch ordering.

Kill: any branch that changes more than 1% NPS, or a node saving that disappears at equal quality.

---

## 5. Tablebase-guided low-material ordering

**Idea:** at low material, use exact TB WDL/DTZ to order moves at the root/endgame, not to replace search. This is a small, deterministic feature and can be gated to positions where TB files are present.

Why it is worth a look: endgame conversion and drawish-material optimism are known leaks; exact TB can fix the ordering and the score without a net.

Prototype:

- When `SyzygyPath` has the position, probe the root and shallow endgame nodes.
- Use WDL/DTZ only for move ordering or a hash-keyed prior; never override search except at TB-exact positions.
- Compare with the current TB handling; measure NPS and conversion on endgame suites.

Kill: no conversion gain, or a measurable NPS cost in non-TB positions.

---

## First results (8 Dec, after writing the bets)

- **TT admission — negative at fixed nodes.** Implemented `TTMinDepth` on branch `research/tt-admission`; tests pass. At 20k nodes, 80-game UHO diagnostic: base scored 56.25% vs `TTMinDepth=2` (43.75%), and 67.5% vs `TTMinDepth=4` (32.5%). The shallow TT entries were doing real work; do not queue. Keep the branch as a tool, not a candidate.
- **Endgame TB pilot — too small to mean anything.** Built a WDL-only H128 student from the 4,999-position Syzygy oracle sample. Val loss fell 0.189 → 0.093, but the held-out WDL classifier predicted “win” on all 499 positions and scored **32.7% accuracy**. That is a data-size/class-balance failure, not a net result. Needs 10M+ sampled TB positions and a material-stratified split before it says anything.
- **Policy salvage — design only.** No oracle labels on this host; the rare-node/compiled-rule plan is written, not tested.
- **Deep-search self-distillation — not run.** `relabel` is ready; it needs deep-search teacher data.
- **TB-guided ordering — not run.**

## Ordering

1. Rare-node LMR policy — best policy salvage; needs oracle labels from the desktop traces.
2. Endgame TB distillation — best side bet; needs 10M+ sampled positions.
3. Deep-search self-distillation — needs GPU and a real student.
4. TB-guided ordering — small; do after the endgame data exists.
5. TT admission — keep as a tool; the fixed-node result was negative.

The common rule: every idea must have a **cheap kill test** before it gets a queue slot. The main agent can run the expensive versions once the cheap gates survive.
