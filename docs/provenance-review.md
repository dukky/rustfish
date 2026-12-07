# Provenance review

This is the public record of where rustfish's search code and constants come from: what was checked,
what was found, what changed and what is still open. It summarises the internal review of 4 Dec 2026
(kept in full on branch `provenance-review`) and is updated as items close. Last update: 7 Dec 2026.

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
| 3d | Singular extension: margin, minimum depth, TT-depth requirement, verification depth, multi-cut, negative extension | Textbook technique (Anantharaman, Campbell and Hsu; multi-cut by Björnsson and Marsland). The full set of values matched one public engine's block of about 2020; each value alone is a natural choice. | **Partly retuned.** The margin and minimum depth are tuned by our own SPSA (480 iterations at 50k nodes: minimum depth moved from 8 to 7; the margin stayed at 2 cp per ply). **Open:** the TT-depth requirement (3 plies), verification depth ((depth-1)/2), multi-cut return value and the one-ply negative extension still have their original values; each is being measured on its own. |
| B3 | Quiet/capture SEE pruning margins | Standard form; values are tunables. | **Keep.** SPSA-tuned (now 19 and 96). |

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
