# Provenance review, 4 Dec 2026

Analysis only (no engine change). Branch `provenance-review`. Two questions
from the owner:

1. Of the items the 26 Nov audit flagged (`docs/ccrl-submission.md`,
   "provenance items 2-3"; plan.md "Provenance audit"), which are generic
   techniques in our own expression and which carry a borrowed specific
   expression (an exact formula with its constants, a distinctive structure,
   a comment or a name)?
2. Why do the clean-room quiet-history rewrites lose (v1 -15.1, v2 -10.8 at
   STC), in behaviour, and what must a history have to match main?

## Summary

- **TT (item 2): RETUNE.** Textbook structure; the age weight (8) and the
  same-key slack (4) are one GPL engine's constants, and a comment names it.
  Choose our own two numbers by measurement, keep the soft age discount (the
  clean-room TT replaced it with a hard rule, a likely reason for its -7.9 at
  LTC), reword the comment.
- **Quiet history (item 3, layout + gravity): KEEP.** Published ideas,
  minimal encoding, own measured bonus and read-out. Part 2 shows a clean
  writer who meets the measured behaviour lands on the same design.
- **Singular extension shape (item 3): RETUNE.** Textbook shape; the
  constant tuple matches a public engine number for number. Replace the
  numbers with measured own values (the queued `se-cheap-*` work does this
  if one passes; else retune main's block in place, keeping its extension
  rate).
- **Why clean-room history loses:** (1) a quadratic bonus that is 2-3x too
  small at depth 1-3, (2) an additive shared piece-to table that corrupts the
  sign the search reads (more quiets get early order and LMR relief, and cut
  less), (3) a from-square context "attacked by a cheaper piece" instead of
  "attacked at all". The bound value does not matter.

## Part 1: provenance review, item by item

Method: main's code was read (`src/tt.rs` `probe`/`store`, `src/search.rs`
history functions and the singular-extension block, `src/main.rs` table
types, `src/tunables.rs`) together with the commits that introduced each item
(`52acfe6` TT buckets, `c54ce02` gravity, `e011524` threat history,
`f1e0ad4` singular extensions). Other engines are judged only from general,
public knowledge of computer-chess practice (Chess Programming Wiki pages on
transposition tables, replacement schemes, history heuristic, singular
extensions, multi-cut); no other engine's source was opened for this review.

### Verdict table

| # | Item | Verdict | Confidence | Action |
|---|---|---|---|---|
| 2a | TT victim choice: `depth - 8 * searches_old`, empty slot first | **RETUNE** | high that 8 is a borrowed constant; medium-high that a retune is enough | pick our own age weight by measurement (TT stress test at long-search depths) |
| 2b | TT same-key overwrite: replace unless the old entry is from this search, not exact, and >= 4 plies deeper; keep the old move when the new store has none | **RETUNE** | as 2a | pick our own slack by the same measurement |
| 2c | `store` comment "Stockfish-style slack of 4 plies" | **REWRITE (comment only)** | high | reword; no behaviour change |
| 3a | Quiet history layout `[side][from attacked][to attacked][from][to]`, i16 | **KEEP** | medium-high | credit "threat-aware history" as a published idea in CREDITS.md |
| 3b | Gravity update `h += d - h*abs(d)/16384` (quiet, continuation, capture) | **KEEP** (optional RETUNE of the bound) | medium-high | none needed; if the owner wants zero overlap, measure a different bound (see Part 2: the bound itself is not where strength lives) |
| 3c | Bonus `min(160*d, 1536)`, equal malus to earlier quiets, halve every 4 searches, sign-based LMR relief and priority ordering | **KEEP** | high | own design and own measurements (search-diagnosis 19 Nov, history agent 21 Nov) |
| 3d | Singular extension: depth >= 8, TT lower/exact bound with TT depth >= depth-3, `sbeta = tt - 2*depth`, verify at `(depth-1)/2` excluding the TT move, +1 / multi-cut `return sbeta` / -1 | **RETUNE** | medium | the shape is textbook; the tuple (2 cp/ply, depth-3, (depth-1)/2, return sbeta) matches a well-known public engine's block of ~2020; replace those numbers with own measured ones (the `se-cheap-*` work or an SPSA of the margin plus own choices for the two depth constants) |
| B3 | Quiet SEE prune `-20*d^2` (captures `-100*d`) | **KEEP** | medium | already tunables (`SeeQuietMargin`, `SeeCaptureMargin`) and measured safe (SEE-scale audit 24 Nov); include in SPSA, nothing to rewrite |
| 1 | Cuckoo upcoming-repetition table | closed | - | clean-room `cleanroom-cycle`, merged 26 Nov |
| - | Licence, credits, identity | closed | - | done 27 Nov |

### 2. Transposition-table replacement and store (`src/tt.rs`)

**What main does.** The table is an array of 64-byte buckets, each holding
four 16-byte slots (key word XOR data word, so a torn write between threads
fails the key check). `probe` returns the first slot whose key check passes.
`store` scans the bucket: a slot with the same position is taken at once; an
empty slot is the next choice; otherwise the victim is the slot with the
lowest `depth - 8 * (searches since it was written)`. For the same position it
overwrites unless all of these hold: the old entry was written in the current
search, the new result is not exact, and the old entry is at least 4 plies
deeper. When the new store carries no move, the old move is kept.

**Generic, own expression.** Buckets sized to a cache line, lockless
XOR-checked slots (Hyatt and Mann's published scheme), depth-preferred
replacement with an age penalty, "exact results always overwrite", and "keep
the old best move if the new result has none" are all textbook (CPW,
"Transposition Table" and "Replacement Strategies") and appear in most modern
engines. Our packing (17-bit move, 5-bit age, depth+1 with 0 = empty) is our
own.

**Borrowed specifics.** The two numbers are the issue: an age weight of 8
plies per search and a same-key slack of 4 plies are, together, the values of
one specific GPL engine's replacement rule, and the comment says so by name.
Neither number was measured here (commit `52acfe6` gives no derivation).

**Verdict: RETUNE** (high confidence that the constants are borrowed;
medium-high that changing them, not the structure, is enough, because the
structure is the textbook one). Pick both numbers by our own measurement and
reword the comment. A note on the clean-room TT's LTC loss (-7.9): it did not
only change constants, it replaced the soft age discount with a hard rule
("any entry from an older search is evicted before any current one"). With
long searches that throws away deep entries from the previous move's search,
which the next search revisits two plies lower; that is a plausible reason it
held at STC and lost at LTC. So the retune should keep a soft discount
(depth minus a per-search penalty) and only choose its size; candidate values
should be screened with the TT stress test from the clean-room spec (12 game
sequences, TT kept between moves) at depth 16-18, small hash, where
replacement matters, then go through LTC non-regression.

### 3a-3c. Quiet history: layout, gravity, bonus (`src/search.rs`, `src/main.rs`)

**What main does.** One table per side indexed by two bits (is the
from-square attacked by the opponent, is the to-square attacked) and by the
from and to squares, stored as i16. At a beta cutoff by a quiet move the move
gets `+min(160*depth, 1536)` (both numbers are SPSA tunables) and every quiet
searched before it gets the same amount negative, in this table and in the
one-ply continuation table `[side][previous to][from][to]`; captures update a
`[side][piece][to][victim]` capture history with the same bonus. All three
use the self-limiting update `h += d - h*|d|/16384`. Every 4 searches all
tables are halved. The search reads history in two ways only: the quiet's
ordering score is history + continuation history (+ killer/counter steps),
and a quiet with a positive history or positive continuation history (or a
killer/counter) is a "priority quiet": ordered before the rest and reduced
one ply less in LMR. Capture history shifts capture ordering (/8) and the
capture SEE-prune threshold (/64).

**Generic, own expression.** The history heuristic (Schaeffer), the
gravity-style self-limiting update (described on CPW and in many public
engine write-ups), butterfly from-to tables, continuation and capture
histories, and the idea of splitting history by whether the from/to squares
are attacked ("threat-aware history", publicly described and now in many
engines) are all published. Our use of them is our own and measured: a
linear bonus (search-diagnosis 19 Nov: 82% of fail highs are at depth 1-3,
where a quadratic bonus barely trained the table), sign-only use in LMR and
ordering (history agent 21 Nov: the sign carries the signal), the 4-search
halving, the single-ply continuation table, the capture-history SEE shift
(22 Nov merge).

**Borrowed specifics?** The two-bit threat layout is the minimal encoding of
the idea: anyone who indexes from/to history by "from attacked, to attacked"
writes `[2][2][64][64]`; it is not a distinctive structure. The bound 16384
is 2^14, the natural largest power of two that keeps an i16 entry plus one
update in range; it coincides with at least one GPL engine's divisor but is
also the obvious choice. No bonus formula, malus rule or read-out matches a
specific engine.

**Verdict: KEEP** (medium-high confidence), with "threat-aware history" named
as a published idea in CREDITS.md. If the owner wants no numeric overlap at
all, the bound can be moved (e.g. 15000 or 20000) as a RETUNE; Part 2 shows
the bound is not what made the clean-room versions lose, and a bound change
alone is cheap to non-regress.

### 3d. Singular extension shape (`src/search.rs`, move loop)

**What main does.** For the TT move, at depth >= `SeMinDepth` (8), not in a
verification search: if the TT entry is a lower bound or exact, at most 3
plies shallower than the node, and not a mate score, search the node again
without that move at depth `(depth-1)/2` on a null window at
`sbeta = tt_score - 2*depth` (`SeMarginPerDepth16` = 32 sixteenths). If that
fails low the TT move is extended one ply; else, at a non-PV node with
`sbeta >= beta`, return `sbeta` (multi-cut); else if the TT score is at least
beta, reduce the TT move by `SeNegativeExtension` (1).

**Generic, own expression.** Singular extensions (Anantharaman, Campbell and
Hsu), the TT-move/exclusion-search form of the test, multi-cut (Björnsson and
Marsland) and negative extensions for non-singular TT moves are all published
and in nearly every strong engine; "verify at about half depth" and "require
a TT entry close to the node's depth" are the natural parameters of the
idea.

**Borrowed specifics.** The combination `tt - 2*depth`, `(depth-1)/2`,
`depth - 3`, `return sbeta` on multi-cut and "-1 when tt >= beta" matches
one well-known public engine's block of about 2020 number for number; the
original commit `f1e0ad4` lists exactly that tuple with no derivation. Each
number on its own is unremarkable; the full tuple is the specific expression.
Our min depth (8) and tunable margin are already different in form.

**Verdict: RETUNE** (medium confidence). No redesign is needed: keep the
textbook shape and replace the numbers with measured own values: the margin
per ply (already a tunable: SPSA it), the TT-depth requirement and the
verification depth (choose by measurement, e.g. extension rate and
first-move cut at d>=8 on the 962 set, then fixed-node games), and the
multi-cut return value. The clean-room SE's LTC loss came from changing the
extension rate (17% of eligible nodes vs 7.3%) and from unbounded singular
chains (SE agent, 3 Dec), not from the shape; `se-cheap-*` (queued) bounds
the chains. Whichever `se-cheap` variant merges also replaces the tuple and
closes this item; if none passes, retune main's block in place, keeping the
extension rate near main's.

### B3. Quiet SEE prune margin

`-SeeQuietMargin * d^2` (20) for quiets and `-SeeCaptureMargin * d` (100) for
captures. An auditor noted it looks like another engine's quadratic/linear
margins with the roles swapped. SEE pruning with depth-scaled margins is
generic; our values differ; both are SPSA tunables, and the SEE-scale audit
(24 Nov) measured the quiet prune safe. **KEEP** (medium); let SPSA move them.

## Part 2: why the clean-room history loses

### Setup
- Builds: the clean-room history v1 (`9bf7c67`, -15.1 at STC) and v2
  (`7d555a5`, -10.8), their base `e0b5a4b6` ("base" below), and one-property
  variants. Each carries the same counters, added at the call site in the
  `negamax_body` move loop (after the move is searched; nothing inside the
  history functions) and dumped after every search. Branches (pushed, not for
  merging): `diag-prov-base` 37c8c5b, `diag-prov-v1` f2fbd79, `diag-prov-v2`
  7cee505, `diag-prov-v2lin` 9556f68, `diag-prov-v2lin-noc` 37b3793,
  `diag-prov-v2lin-ctxb` 9d8de9a, `diag-prov-v2lin-ctxb16` a310acf,
  `diag-prov-basequad` f2f74e4, `diag-prov-base-fromlesser` 3445fc4. The
  instrumented base reports bench 202863, equal to its trailer (the counters
  change nothing). Scripts: `scripts/diag/prov/` on this branch (`instr.py`
  adds the counters, `run.py` runs a position list, `an.py` prints the
  tables, `match.py` is a small paired match runner).
- Positions: the 962-position set (diag-mid300 + the 662 diag-suite FENs),
  depth 13, `ucinewgame` before each position (history starts empty and is
  built by that search), Hash 64, 1 thread, laptop (M3), at most 6 processes.
- Noise: fixed-depth searches are deterministic, so Hash 32/128 runs were
  identical to Hash 64 (useless as seeds). The no-op control is a tiny change
  of an ordering constant (`ThreatEscapeBonus` 8085 -> 8000 and 8170): total
  nodes +0.5% / +0.3%, first-move cut within 0.03 pt in every depth bucket up
  to depth 8 (0.08 pt at 9+), every value-bucket share within 0.3 pt. The 95%
  bootstrap interval on a paired node ratio is about +-2.5%.

Variants (each changes one property):

| name | what it is |
|---|---|
| base | main-era history (`e0b5a4b6`) |
| v1, v2 | the clean-room versions as tested (v1: caps 7500/7500; v2: 12000/3000) |
| v2lin | v2 with main's linear bonus (160 per ply, max 1536) instead of `min(20d^2+40d, 1800)`; v2 shares this bonus with the continuation and capture histories, so they change too |
| v2lin-noc | v2lin without the additive piece-to danger table (plain from-to table, cap 15000) |
| v2lin-ctxb | v2lin with the danger context moved into the from-to table as an index (four from-to tables by context) instead of a separate additive table |
| v2lin-ctxb16 | v2lin-ctxb with every cap at 16384 |
| basequad | base with v2's quadratic bonus |
| base-nothreat | base with `ThreatHistory=false` (plain from-to table) |
| base-fromlesser | base with the from-square bit "attacked by a cheaper piece" (v2's definition) instead of "attacked by any piece" |

v2lin-ctxb16 and base-fromlesser are the same function reached from opposite
sides; they gave identical counters and node counts (182.6M) on all 962
positions, a check on the method.

### Results: tree size and ordering by depth

Nodes: paired geometric-mean ratio vs base. Depth cells: first-move cut rate
at fail-high nodes as the difference from base in percentage points (base
row: the rate itself).

| variant | nodes | d1 | d2 | d3 | d4-5 | d6-8 | d9+ |
|---|---|---|---|---|---|---|---|
| base | 178.4M | 78.43 | 81.30 | 85.17 | 88.50 | 90.26 | 92.89 |
| no-op (2 runs) | +0.3, +0.5% | -0.03, -0.02 | 0, -0.02 | -0.01, 0 | -0.02, -0.03 | -0.03, -0.03 | -0.08, -0.01 |
| v1 | +2.9% | -0.38 | -0.35 | -0.35 | -0.32 | -0.20 | -0.24 |
| **v2** | **+5.0%** | **-0.57** | **-0.52** | **-0.39** | **-0.37** | **-0.29** | **-0.26** |
| v2lin | +2.2% | -0.31 | -0.27 | -0.23 | -0.20 | -0.08 | -0.06 |
| v2lin-noc | +1.8% | +0.01 | -0.13 | -0.22 | -0.20 | -0.13 | -0.14 |
| v2lin-ctxb | +1.2% | -0.07 | -0.08 | -0.12 | -0.20 | -0.19 | -0.24 |
| v2lin-ctxb16 = base-fromlesser | +2.6% | +0.04 | -0.03 | -0.10 | -0.24 | -0.18 | -0.25 |
| basequad | +1.2% | -0.08 | -0.08 | -0.14 | -0.13 | -0.05 | -0.07 |
| base-nothreat | +2.1% | -0.04 | -0.13 | -0.09 | -0.17 | -0.07 | -0.18 |

Late quiets (quiets searched after the first move): share that are
"priority" (positive history or continuation history, or killer/counter:
ordered first and reduced one ply less), their cut rate, and how often a
reduced priority quiet is re-searched (the LMR relief paying off):

| variant | priority share d1 / d4-5 / d9+ | priority cut % d4-5 / d9+ | re-searched % d4-5 / d9+ |
|---|---|---|---|
| base | 45.8 / 16.9 / 16.5 | 5.27 / 1.97 | 4.8 / 1.7 |
| v2 | 53.6 / 19.4 / 19.1 | 4.92 / 1.79 | 4.4 / 1.5 |
| v2lin | 51.3 / 18.7 / 18.6 | 5.05 / 1.83 | 4.6 / 1.5 |
| v2lin-ctxb | 47.7 / 17.9 / 17.8 | 5.11 / 1.89 | 4.6 / 1.5 |
| base-nothreat | 48.3 / 18.4 / 19.0 | 4.96 / 1.77 | 4.4 / 1.6 |

Value distribution of the quiet history read for late quiets at depth 1-3,
share % (cut rate % in that bucket):

| variant | <= -2000 | -1999..-1 | 0 | 1..499 | 500..1999 | 2000..7999 | >= 8000 |
|---|---|---|---|---|---|---|---|
| base | 9.8 (1.7) | 37.9 (2.0) | **24.4** (2.3) | 6.2 (**7.7**) | 8.2 (9.2) | 10.6 (12.0) | 3.0 (19.0) |
| v2 | 19.8 (1.7) | 38.4 (2.4) | **6.9** (2.1) | 6.6 (**6.0**) | 11.3 (7.3) | 14.4 (10.9) | 2.7 (19.7) |
| v2lin-ctxb | 10.3 (1.7) | 39.0 (2.1) | 20.2 (2.3) | 6.4 (7.1) | 9.3 (8.3) | 12.4 (11.3) | 2.5 (20.8) |

At depth 4+ v2 puts 49% of late quiets at -2000 or below (base 30%), and its
small positive values cut 2.1% (base 3.0%). In the sign table at depth 4+
(history > 0, continuation > 0), the cell "history positive, continuation
not" grows from 6.9% to 9.8% of late quiets while its cut rate falls from
2.83% to 2.40%; the both-positive cell is unchanged (4.3-4.5%, ~9.5% cut).
Continuation-history distributions move only through the bonus.

How fast an entry saturates: consecutive same-sign updates needed to reach
half the bound (from the bonus/bound ratio):

| table | d1 | d2 | d3 | d6 | d9+ |
|---|---|---|---|---|---|
| main (bound 16384, 160/ply up to 1536) | 71 | 35 | 23 | 12 | 7 |
| v2 from-to (12000, 20d^2+40d up to 1800) | 138 | 52 | 27 | 8 | 4 |
| v2 danger table (3000, same bonus) | 34 | 13 | 7 | 2 | <1 |

### Findings (top three reasons, largest first)

**1. The bonus is too small where most cutoffs happen.** v2's quadratic bonus
gives 60 at depth 1 and 160 at depth 2, against main's 160 and 320, and 82%
of fail highs are at depth 1-3 (search diagnosis, 19 Nov). The tables learn
2-3 times slower from shallow cutoffs, and a deep cutoff now weighs 30 times
a depth-1 one instead of 10. v2 shares this bonus with the continuation and
capture histories, so it also slows the capture-history signal that shifts
capture ordering and the capture SEE prune. Evidence: v2 -> v2lin (bonus
only) recovers 2.8% of nodes and 0.17-0.26 pt of first-move cut at every
depth, the largest single recovery. On main's own layout the same quadratic
bonus (basequad) costs +1.2% nodes and 0.05-0.14 pt: it hurts more combined
with the shared table. Main's linear shape was itself the measured fix of
this problem (16 d^2 -> 160 d, 19 Nov), which the clean-room writer could not
see.

**2. The additive coarse table corrupts the sign.** The search uses quiet
history mostly through its sign. v2 adds a `[piece][to]` table shared by all
moves of that piece kind to that square in that danger context. A move never
tried from its from-square now reads the shared table instead of 0: the zero
bucket falls from 24% to 7% of late quiets, and small positive values become
much less predictive (cut 7.7% -> 6.0% at depth 1-3, 3.0% -> 2.1% at 4+).
The shared table has a tiny bound (3000) and receives every malus of every
early quiet of that piece to that square, so it acts like a latch: two
depth-6 updates take it past half its range, one depth-9 update moves it 60%
of the way. Result: 8 pt more late quiets are priority quiets at depth 1 and
2.5 pt more at depth 4+; they cut less, and the reduced ones are re-searched
less often, so the extra one-ply LMR relief is spent on moves that rarely
matter. Evidence: v2lin -> v2lin-ctxb (only the additive table replaced by an
index) recovers 0.24 / 0.19 / 0.11 pt of first-move cut at depth 1 / 2 / 3
and 1% of nodes; removing the table (v2lin-noc) recovers the same at depth
1-2. v1 and v2 differ only in how much weight the shared table gets; their
metrics are close, which fits their STC results (-15 and -11, each +-7) not
being clearly different.

**3. The from-square context must be "attacked by anything", not "attacked
by a cheaper piece".** With the bonus and the additive table fixed
(v2lin-ctxb), the shallow gap is gone but depth 4+ still loses ~0.2 pt. That
gap is the definition of the from-square bit: main's "the opponent attacks
this square" versus v2's "a cheaper enemy piece attacks this piece". Changing
only that bit on main (base-fromlesser) gives +2.6% nodes and -0.18 to -0.25
pt at depth 4+, about as much as turning the threat context off entirely
(base-nothreat, +2.1%). The narrow bit misses pieces attacked by equal or
larger pieces and attacked pawns; it does not separate "this piece is under
attack and the move answers it" from "a quiet reshuffle".

**Not a cause: the bound.** v2lin-ctxb (all caps 15000) vs v2lin-ctxb16
(16384): differences of about twice the no-op spread with mixed sign. Any
bound in this range behaves the same; the 16384 value is not where strength
lives.

**From ordering to Elo.** Together the three make the v2 tree 5% larger at
equal depth with worse ordering at every depth. At our branching factor
(~1.7-1.8 per ply) 5% is roughly a tenth of a ply, worth a few Elo at STC by
itself, and the misplaced LMR relief and slower capture-history learning add
to it.

**Game screen (inconclusive, does not confirm).** A local paired match,
v2lin-ctxb vs v2 (962 openings from the position set, 30 ms per move, 4
workers, score adjudication, `scripts/diag/prov/match.py`), stood at
-10.1 Elo [-24.7, +4.6] after 328 pairs (656 games, pentanomial [11, 72, 174, 67, 4]) when stopped for time. That is the opposite sign of the
ordering prediction, with the interval including zero. Confounds: v2lin-ctxb
is a diagnostic build that computes its danger context per move from the
board (main reads two bits of one mask) and measured about 3% slower than v2
in interleaved bench runs, which cancels most of its 3.8% node saving at
equal depth; 30 ms per move is far shorter than the STC where v2 lost; and
the sample is small. Treat it as a hypothesis to check, not a verdict: a
clean writer must keep the context read as cheap as main's (one mask, two
bit tests), and any candidate needs the CI SPRT. The ordering findings above
explain why v2 (equal NPS to main) is weaker per node; they do not by
themselves prove the Elo split between the three causes.

**Deeper search (depth 16, the 300 diag-mid300 positions, base vs v2).** The
gap holds: v2 +4.3% nodes [+0.3, +9.3], first-move cut -0.51 / -0.38 / -0.42
/ -0.32 / -0.19 / +0.01 pt at depth 1 / 2 / 3 / 4-5 / 6-8 / 9+. So the loss is
not a short-search artefact; it should carry to LTC.

## Behaviour spec for a future clean writer (quiet history)

Plain properties, measured above; no code or formula from main's history
functions. A history that meets them should match main within noise.

1. **What the sign means.** The search uses quiet history mostly as a yes/no
   signal (positive: searched among the first quiets and reduced one ply
   less). The value that decides the sign must be learned for that exact move
   (from-square and to-square) in its context. A move with no evidence must
   read exactly zero. Do not add a coarser shared table (piece-to, to-square)
   into the signed value; if a generalising term is wanted, keep it out of
   the sign test and use it only to order moves within a group (untested).
2. **Context by indexing, not by adding.** Split the move-specific table by
   context (one table per context), do not add a context table to a
   context-free one. Context bits that work: "the opponent attacks the
   from-square" (any attacker) and "the opponent attacks the to-square" (any
   attacker). "Attacked by a cheaper piece" for the from-square is measurably
   worse: as bad as no context at depth 4+.
3. **Update size by depth.** Shallow cutoffs must teach. The depth-1 update
   should be about 1% of the bound, growing roughly in proportion to depth up
   to about 10% of the bound by depth ~10 (deepest/shallowest ratio about 10,
   not 30). In consecutive same-sign updates to reach half the bound: about
   70 at depth 1, 20-25 at depth 3, about 7 at depth 9+. Every quiet searched
   before the cutting move gets the same-size negative update.
4. **Bound and self-limiting update.** Any update that converges smoothly to
   a fixed bound works; bounds of 15000 and 16384 measured the same. Use one
   bound for the whole move-specific value (not two small bounds summed).
5. **Shared bonus.** Continuation and capture history use the same
   depth-to-bonus rule. Capture history also shifts the capture SEE prune, so
   slowing its learning has a second cost.
6. **Ageing.** Halve all history tables every 4 searches, clear them on a new
   game; helper threads copy them.
7. **Acceptance screen before any SPRT.** On the 962 set at depth 13
   (`scripts/diag/prov/`), against main with a no-op control alongside:
   first-move cut within 0.05 pt of main in each depth bucket up to depth 8,
   priority share of late quiets within 0.5 pt at depth 4+, the share of late
   quiets reading exactly 0 within a few points of main at depth 1-3, total
   nodes within +-1%. Then STC and LTC non-regression.

What these properties imply: a writer who meets 1-4 ends up with
context-indexed from-to tables, a self-limiting update, and a bonus about
linear in depth, which is main's design. v2lin-ctxb16 differs from main only
in the from-square bit; with main's bit it would be the same function. That
supports the owner's view: the efficient form of this standard technique
looks like main's because the measurements push it there, not because it was
copied.

## Recommendation: what still needs changing before Rustduck 1.0

1. **Reword the `src/tt.rs` `store` comment** that names another engine (5
   minutes, bench-identical).
2. **TT: retune the two constants**, keeping the structure and the soft age
   discount. Screen candidate pairs (age weight, same-key slack) with the TT
   stress test at long-search depths and small hash, then one LTC
   non-regression. Do not redesign: the one redesign we tried lost at LTC.
3. **Singular extension: retune the constant tuple.** If a `se-cheap-*`
   branch passes its LTC, that closes it. If none does, change main's block
   in place (own margin from SPSA, own TT-depth and verification-depth
   choices, multi-cut return value) while holding the extension rate near
   main's ~7% of eligible nodes, then LTC non-regression.
4. **Quiet history: no rewrite.** Add "threat-aware history" (indexing
   history by whether the from/to squares are attacked) and the gravity
   update to the published ideas in CREDITS.md. If the owner still wants a
   numeric change, move the bound (15000 measured the same as 16384) and run
   one non-regression; a fourth structural rewrite is not justified by
   anything found here.
5. **Quiet SEE prune margin:** nothing to do beyond letting SPSA tune it.

These are the reviewer's verdicts; the owner decides.
