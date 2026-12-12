# Rustduck 1.0 (draft release notes)

> Draft for the release planned for Sunday 13 December 2026. Before publishing, replace
> the four placeholders in the "Release candidate" table below (and nowhere else) with
> the release-candidate ladder and the release workflow's bench.

**Rustduck 1.0** (UCI `id name Rustduck 1.0`, `id author dukky`), from
https://github.com/dukky/rustduck.

Rustduck is a UCI chess engine written in Rust, with no dependencies beyond the Rust
standard library. 1.0 is its first public release. It was called rustfish during
development; it was renamed because another engine already uses that name.

## Release candidate

| | |
|---|---|
| Commit | `{{RC_SHA}}` |
| Strength | **{{LADDER}}** (self-tested, CCRL Blitz scale; not an official CCRL rating), 95% interval {{LADDER_CI}} |
| Bench | `{{BENCH}}` nodes (every binary must print this for `bench`) |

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
binary must print the bench count in the table above.

## Strength

Rustduck 1.0 measured the strength in the table above on our own ladder. Rustduck has
not been tested or listed by CCRL. The latest ladder before the code freeze (12 December
2026) measured 3677, 95% interval 3662-3692.

How that number is measured:

- 440 games at 120+1 against 11 engines with published CCRL Blitz ratings, from 3487
  to 3773, one CPU each, 64 MB hash, 3-4-5-piece Syzygy tablebases for every engine that
  supports them, openings from a standard public book, on GitHub Actions runners.
- The time control is scaled by each runner's measured speed relative to CCRL's
  reference machine (Stockfish 10 speed, measured under full load), so games get roughly
  the thinking time CCRL games would.
- One rating is fitted against the anchors' CCRL ratings; the interval combines the
  game statistics with the anchors' own rating uncertainty.

This is **our own estimate on the CCRL scale, not a CCRL rating**. CCRL testers use
different hardware, books, GUIs and opponents, and their result may differ, quite
possibly downward. The method and its history are in `README.md` and
`tests/ladder-log.jsonl`.

## What is in it

**Evaluation**
- NNUE: (768 inputs x 16 mirrored king buckets -> 1536) x 2 -> pairwise head -> 8 output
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

## For testers

- **Rated configuration:** every strength figure we publish was measured with `Threads=1`.
- **Threads:** Lazy SMP, up to 32 threads. In our self-play tests 4 threads measured about +80 Elo over 1
  thread (short time control); 8 or more threads work but have not been measured yet.
- **Hash:** 1-2048 MB (default 64); 256 MB or more is recommended for longer time controls. Each search
  thread also uses a 32 MB evaluation cache, and the embedded net takes about 40 MB.
- **Which binary:** `x86-64-v3` for x86-64 CPUs from 2013 on (Intel Haswell and later, every AMD Ryzen),
  `x86-64-v2` for older ones. SIMD kernels (AVX2, AVX-512, VNNI) are chosen at run time in every build, so
  there is no separate AVX-512 binary; `bench` prints the one in use (`NNUE SIMD`).
- **Large pages:** not used on Windows yet. On Linux the engine asks for transparent huge pages.
- **Tablebases:** Syzygy probing up to 5 pieces by default (`SyzygyProbeLimit` 5) once `SyzygyPath` is set;
  raise the limit for 6- and 7-piece tables (the prober was validated on 3-5-piece tables only).
- **Check a download:** type `bench` in a console; the node count must match the release notes.

## Known limitations

- Syzygy tablebases: 3-4-5 pieces by default (`SyzygyProbeLimit` 5, `SyzygyPath` empty
  until set). The prober was validated against 3-5-piece tables; 6- and 7-piece tables
  follow the same format but were not validated.
- No pondering, no MultiPV, no Chess960, no `go mate` or `searchmoves`.
- Multi-threaded play was measured at 4 threads (STC); more threads work but are
  untested for strength.
- No Windows large pages yet.
- The binaries are not code-signed: macOS may need `xattr -d com.apple.quarantine
  <file>`, and Windows SmartScreen may ask for confirmation.
- The search tuning constants are compiled in; they are UCI options only in a
  `--features tune` build, used for tuning.

## Credits and licences

- Rustduck is licensed under the Apache License 2.0 (`LICENSE`).
- No code was copied from other engines: every file was written for this project. We
  also checked the search's numeric values against published work and public engines;
  the few that matched another engine's are credited in `CREDITS.md`, and
  `docs/provenance-review.md` records how each value was reached, what was checked and
  what is still open.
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
