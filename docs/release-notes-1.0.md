# Rustduck 1.0 (draft release notes)

> Draft for the release planned for Sunday 13 December 2026. Fill in the marked
> placeholders from the release-candidate ladder and the release workflow before
> publishing. Until the rename lands, the crate, binary and repository are still
> called `rustfish` (see `docs/rename-rustduck.md` on branch `release-rename-rustduck`).

Rustduck is a UCI chess engine written in Rust, with no dependencies beyond the Rust
standard library. 1.0 is its first public release. It was called rustfish during
development; it was renamed because another engine already uses that name.

## Downloads

Pick the binary for your machine from the release page. Files are named
`rustduck-1.0-<os>-<tier>`; check them against `SHA256SUMS`.

| Your machine | File |
|---|---|
| Windows / Linux PC with AVX2 (Intel Haswell 2013 and later, every AMD Ryzen) | `windows-x86-64-v3.exe` / `linux-x86-64-v3` |
| Older x86-64 PC without AVX2 | `windows-x86-64-v2.exe` / `linux-x86-64-v2` |
| Mac with Apple Silicon | `macos-arm64` |
| Intel Mac | `macos-x86-64` |
| Linux on 64-bit ARM | `linux-aarch64` |

The `v3` binaries detect AVX-512 and VNNI at startup and use them when present; there
is no separate AVX-512 build. To check a download, type `bench` in a console: every
binary must print the same node count.

- Bench signature: **TODO (from the release workflow; equals the newest `Bench:` trailer)**

## Strength

**TODO: release-candidate ladder of Sun 13 Dec.** The latest ladder before the
code freeze (11 December 2026, main `11c9869`) measured **3663 on the CCRL Blitz
scale, 95% interval 3648-3678**.

How that number is measured:

- 440 games at 120+1 against 11 engines with published CCRL Blitz ratings, from 3487
  to 3773, one CPU each, 64 MB hash, 3-4-5-piece Syzygy tablebases for every engine that
  supports them, openings from a standard public book, on GitHub Actions runners.
- The time control is scaled by each runner's measured speed relative to CCRL's
  reference machine (Stockfish 10 speed, measured under full load; mean factor 1.21,
  so games ran about 21% longer than the nominal 120+1).
- One rating is fitted against the anchors' CCRL ratings; the interval combines the
  game statistics with the anchors' own rating uncertainty.

This is **our own estimate on the CCRL scale, not a CCRL rating**. CCRL testers use
different hardware, books, GUIs and opponents, and their result may differ, quite
possibly downward. The method and its history are in `README.md` and
`tests/ladder-log.jsonl`.

## What is in it

**Evaluation**
- NNUE: (768 inputs x 16 mirrored king buckets -> 1024) x 2 -> pairwise head -> 8 output
  buckets, embedded in the binary. AVX2, AVX-512, VNNI and NEON kernels chosen at
  startup.
- Training data: Rustduck's own self-play plus Leela Chess Zero test80 data (see
  "Credits and licences"). The trainers (`tools/nnue-trainer*`) are part of this
  repository.
- A hand-written evaluation remains as a fallback (`UseNNUE=false`).

**Search**
- Principal variation search with aspiration windows, iterative deepening and a
  transposition table.
- Pruning and reductions: null-move pruning, reverse futility, razoring, move
  futility, late-move pruning and reductions, SEE pruning, ProbCut, internal iterative
  reductions.
- Check extension; singular extensions with multi-cut and negative extensions.
- Move ordering: transposition-table move, SEE-ordered captures with capture history,
  killers, counter moves, threat-aware quiet history and continuation history.
- Correction history on the static eval; upcoming-repetition (cycle) detection.
- Lazy SMP for more than one thread.
- Syzygy tablebase probing (WDL and DTZ), with a prober written for this project.
- Time management for sudden death, increment and `movestogo` controls.

## UCI options

| Option | Default | Notes |
|---|---|---|
| `Hash` | 64 | transposition table in MB (1-2048); 256 or more for long games |
| `Threads` | 1 | search threads (Lazy SMP), up to 32 |
| `Clear Hash` | button | empties the transposition table |
| `Move Overhead` | 10 | ms kept back per move; raise to 50-100 if it loses on time (slow GUI, online play) |
| `SyzygyPath` | empty | tablebase folder(s), separated by `;` on Windows and `:` elsewhere |
| `SyzygyProbeLimit` | 5 | largest piece count probed (0-7) |
| `EvalFile` | empty | load another net file; empty uses the embedded net |
| `UseNNUE` | true | false switches to the hand-written evaluation (much weaker) |
| `FtStore` | auto | net storage format for A/B tests; leave at `auto` |
| `OwnBook` | false | built-in opening book; use the GUI's book instead |
| `BookStyle`, `BookFile` | normal, empty | only used with `OwnBook` |

Supported `go` parameters: `wtime`, `btime`, `winc`, `binc`, `movestogo`, `movetime`,
`depth`, `nodes`, `infinite`. Extra commands for testing: `bench`, `perft`, `perfttest`.

## Build from source

Needs only a Rust toolchain (stable, edition 2021):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release   # tuned for this CPU
./target/release/rustduck                                # UCI engine
printf 'bench\nquit\n' | ./target/release/rustduck       # node count must match the signature above
```

On x86-64, `target-cpu=native` (or at least `x86-64-v3`) matters: the default target
lacks POPCNT and AVX2. On Apple Silicon a plain `cargo build --release` is as fast.

## Known limitations

- No pondering, no MultiPV, no Chess960, no `go mate` or `searchmoves`.
- Multi-threaded play was measured at 4 threads (STC); more threads work but are
  untested for strength.
- The Syzygy prober was validated against 3-5-piece tables; larger tables follow the
  same format but were not validated.
- The binaries are not code-signed: macOS may need `xattr -d com.apple.quarantine
  <file>`, and Windows SmartScreen may ask for confirmation.
- The search tuning constants are compiled in; they are UCI options only in a
  `--features tune` build, used for tuning.

## Credits and licences

- Rustduck is licensed under the Apache License 2.0 (`LICENSE`).
- No code was copied from other engines. Techniques and constants from published work
  are credited in `CREDITS.md`; `docs/provenance-review.md` records how the search's
  values were reached and what was checked.
- **Training data notice:** the embedded network is a Produced Work, trained in part on
  the Leela Chess Zero training data (test80 run, 2024), which is (c) its contributors
  and made available under the Open Database License 1.0; rights in its individual
  contents are under the Database Contents License 1.0.
- Testing used fastchess, the CCRL-rated anchor engines listed in `CREDITS.md`, an
  opening book from the Stockfish project's public books, and the Lichess tablebase API
  as an oracle for the prober. Thanks to all their authors and to the CCRL testers.
- AI disclosure: Rustduck is written almost entirely by AI coding agents (the earliest
  versions with OpenAI models, since then nearly all by Anthropic's Claude models in
  Claude Code) under the direction
  of its maintainer, who sets the goals and rules and decides what ships. Every engine
  change is accepted or rejected by statistical game tests, not by review alone. See
  the README.
