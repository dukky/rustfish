# Threat inputs (A3, 3-4 Dec 2026)

Brief: `docs/threat-inputs-brief.md`. Branches: `threats-g13` (trainers +
engine, `THREATS` off), `threats-g13-zero` (speed probe). Earlier rounds
(12-13 Nov, gen 8 kb8m): `threat-inputs-v2`, `cuda-threats`,
`threats-fast`; all our own sessions' work, ported here.

## Why a threat input at all

The feature transformer is linear in piece-square features: an
accumulator is a sum of one row per piece. "This piece can be taken for
free" is a property of the *relation* between pieces (attackers, defenders,
blockers on the rays between them), i.e. a high-order nonlinear function of
the piece set. A 1024-wide SCReLU FT plus a 32-wide pairwise head can only
approximate it from sums of independent piece rows, and the cases that
matter (a piece hanging after the last capture of a qsearch line, a fork
the static eval sees after the horizon) are exactly where the eval is
called most: every qsearch stand-pat. Search resolves captures, but each
stand-pat still has to price the position the side to move leaves behind,
and a net that knows which pieces are loose can discount them directly.

So the design question is not *whether* tactics information helps the eval
(fixed-depth games said it does: +58 at depth 9 on gen 8), but which
summary of the attack relations is worth its update cost.

## Feature set: `ep` (en prise), 1 block of 768 rows

For each non-king piece, one bit: **en prise** = attacked by an enemy piece
of lower value (P < N = B < R < Q), or attacked by any enemy piece (king
included) and defended by no own piece (king included). Plain attack sets
on the current occupancy: no x-rays, no pins, no side-to-move term. It is
a position property, so both perspectives activate the same pieces.

Index: the piece's own feature with the king bucket's offset replaced by
the threat block's, `(KB + 0) * 768 + side*384 + kind*64 + (o(sq) ^ m)`:
same perspective-relative side, orientation and mirror flip as the piece
rows, one shared (unbucketed) block. Rows: 768, of which 640 can be live
(king rows never fire; pawn rows on ranks 1/8 never exist). Net size
+768 x 1024 x 2 B = +1.5 MB (25.7 -> 27.3 MB).

Why this and not a richer set (per piece: attacked-by-type x defended-by-type,
or attacker/victim pairs, 6-12 blocks):

- **Update cost is the binding constraint.** The engine must apply every
  changed threat row on every evaluated ply. A move changes the attack sets
  of every piece on the rays through its from- and to-squares, so a
  "who attacks me, by what" set changes several rows per ply per
  perspective; `ep` changes ~1 (measured on gen 8: 0.96 rows per quiet
  child, 2.17 per capture child, per perspective). `ep` alone already cost
  20-30% NPS on gen 8, which ate its eval gain at STC (-10.2) and left LTC
  about even (-7.0 +-12).
- **Information per row.** "En prise" is the decision-relevant summary of
  the attack relations (it already folds in attacker value and
  defence); "attacked" or "defended" alone fire on most pieces and say
  little. The 2-block attacked/defended set (`ad`, engine-only on
  threat-inputs-v2) gave no loss gain on a small test (12 Nov).
- **Training data is quiet.** Datagen keeps quiet positions, so en-prise
  pieces are rare in training: on valL1008 the mean is **0.42 active threat
  features per position** (max 9; **none in 68%** of positions; val-g12
  slice: 0.38, none in 70%). The net only learns a row from positions where
  it fires; richer sets would add rows that are mostly learned from the
  same 30% of positions.

## Expected active features

- Training positions: mean 0.42, max 9 (valL1008, 1M positions); at most
  30 by construction (kings never), so a sample holds <= 32 + 30 features
  (`Sample` MAXF 64).
- Search: more in tactical lines (qsearch after captures); per evaluated
  ply ~1 changed row per perspective (gen 8 measurement above), and about
  half of all plies change none.

## Engine update strategy and cost

Incremental and lazy, in the existing accumulator stack
(`src/nnue.rs`, "threat inputs"):

- A ply's piece bitboards come from the ply below plus the move's delta
  when the ply is materialised (not at `push_move`), and its threat
  bitboards (`threat_bbs`: both sides' attack maps from movegen's
  `threat_maps_bb`, ~20 ns) are computed only for plies an eval needs.
- The changed threat rows (`new ^ old` per piece class) join the move's
  piece rows in **one** update pass: padded with a zero row to the
  unrolled 1+1 / 1+2 / 2+2 kernel shapes (plain, output-fused and the
  pairwise-head fused kernel), longer lists pre-applied into a temporary.
  Plies whose threat bitboards did not change take the old path unchanged.
- The finny table stores each entry's threat bitboards, so a king-bucket
  refresh applies only the threat rows that differ from the cached ones.

Cost model: one extra 2 KB row load per changed row (~40 ns, bandwidth
bound) plus ~20-30 ns of bitboard work per evaluated ply, against ~280 ns
per eval without threats: +15-25% per eval, i.e. -10-20% NPS. Measured:
see "Speed" below.

## Checks

- Trainers (`tools/nnue-trainer`, `tools/nnue-trainer-cuda`): `--threats ep`
  (global flag, every subcommand). Tests: hand-checked masks and indices
  (the engine has the same cases), naive cross-check over random boards,
  finite-difference gradients on threat rows, `--mirror`, exact zero-row
  warm start (also with `--factorise` and `--head`), batch kernels vs the
  reference with threats (kb8m, kb16m, pairwise head) for every ISA.
- CPU vs CUDA (1080 Ti), kb16m factorised H 256 pairwise H1 32, 2 x 500k
  positions from scratch: **identical to 6 digits** (val 0.081336 /
  0.075198, quantised 0.081421 / 0.075200 both); CUDA deterministic across
  `--threads`; `--threats none` byte-identical to the frozen gen 13 trainer
  (`nnue-trainer-cuda-cap32`).
- Engine: `THREATS = None` bench 176388 (= main). Incremental vs scratch
  with threats for none / m1 / kb4 / kb8m / kb16m (head path included),
  `run_list` vs scalar, threat bitboards vs a naive attacker scan.
  `THREATS = EnPrise` with the gen 13 net plus zero threat rows: bench
  176388 (identical tree), `cargo test` incl. the head fixture passes.
  `head_check.py --threats ep` (2000 valL1008 positions, H 256 kb16m test
  net): engine vs trainer mean 0.243 cp, p95 0.47, max 0.52.

## Results

### Speed (CI speed-compare, gen 13 shape, same tree)

A pure per-node cost: the gen 13 net plus zero threat rows under
`THREATS = EnPrise` searches the identical tree (bench 176388) and is
timed to depth 13 against the same engine with `THREATS = None`; 8 x86
runners (default build + AVX2) and one arm runner, A/A control each.

| run | build | x86 default | x86 AVX2 | arm | A/A |
|---|---|---|---|---|---|
| 1 (47196485539) | 08823aa vs a716d65, kernels 1+1..2+2 | -23.5% | -25.0% | -17.1% | within +-1% |
| 2 (47197879575) | bec71ac vs 7867145, + 3+3 / 4+4 | **-22.0%** | **-22.6%** | **-18.3%** | within +-1.2% |

(medians of the per-runner medians; per-runner ranges -20.8..-22.9 and
-21.8..-23.6 in run 2). The extra kernel shapes removed the
`run_list_long` temporary pass (~8% of the probe's samples on M3) and won
about 1.5 points on x86. The rest is inherent in the design: threat
bitboards per evaluated ply plus the extra row traffic, the same -20%
class as on gen 8 (-19.7% M3, -21% x86 there). H1536 lost its STC on a
smaller NPS loss, so the net has to be clearly better to pay for this.
