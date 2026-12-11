# Rustduck

Rustduck (called rustfish until December 2026; the repository keeps that name) is a
chess engine in Rust with no dependencies beyond the standard library.
Stockfish 17 at skill level 17 (the original goal) is passed; the targets are
now places on the CCRL Blitz list (single-CPU engines, best versions; numbers in
`scripts/ccrl-targets.json`):

| Target | CCRL Blitz | Status |
|---|---|---|
| Short term | 3400 | reached 2026-11-06 |
| Mid term: top 100 | 3506 | reached 2026-11-13 (3562), now ~100 Elo clear |
| Next | 3700 | ~23 Elo to go |
| Long term: top 10 | 3751 | #10 |

Rustduck measures **3677** (CCRL ladder 2026-12-12, CI 3662–3692, 440 games at 120+1 against 11 CCRL-rated anchors from 3487 to 3773, main `ecd68ce`: H1536 net on the gen 18 recipe, trained partly on Leela Chess Zero test80 data, plus a tuned search stack). Ladders since 2026-12-11 scale the time control to CCRL's reference machine (runner speed measured under load; factor 1.15 this run). The previous ladder (2026-12-11, g18 net) read 3663. Ladders before 2026-11-21 19:00 used an anchor set mostly below rustfish
and read high; compare only ladders on the current set. History in `tests/ladder-log.jsonl`. In the first run of the
2026-11-28 ladder the three Koivisto anchors stopped responding with tablebases
set and forfeited every game (it read 3720); they were replayed without
tablebases, and 3641 combines that replay with the other eight anchors.

**Live progress dashboard: https://rustfish-dash.dev.duk.im**: current strength,
the test in flight, the merge queue, recent results, strength over time and the
roadmap. It reads everything live from this repository (`tests/*.jsonl`, the
`queue-state` branch, `plan.md`, `scripts/queue-settings.json`) and GitHub
Actions, so it never needs updating by hand; redeploy only when
`deploy/dashboard/` itself changes (see its README).

| | |
|---|---|
| Strength | **3666** CCRL Blitz (ladder 2026-12-06, CI 3651–3680); live on the dashboard |
| Roadmap | [`plan.md`](plan.md) |
| How changes are tested and merged | [`docs/development.md`](docs/development.md) |
| Working on the code | [`AGENTS.md`](AGENTS.md), and [`docs/handoff.md`](docs/handoff.md) for a new agent |
| Engine | NNUE: (768 inputs x 16 mirrored king buckets -> 1024) x 2 -> pairwise head -> 8 output buckets; PVS alpha-beta search with capture/continuation history, singular extensions, NMP, LMR, ProbCut |
| Training data | Rustduck's own self-play (~9B positions) plus Leela Chess Zero test80 data (from gen 14, ODbL; see CREDITS.md) |
| NNUE | [`docs/nnue.md`](docs/nnue.md), experiments in [`docs/nnue-experiments.md`](docs/nnue-experiments.md) |

## Licence

Apache License 2.0 (see [`LICENSE`](LICENSE)). Credits for the published ideas and the tools Rustduck
uses are in [`CREDITS.md`](CREDITS.md).

## AI disclosure

Rustduck is built almost entirely by AI coding agents working under the direction of its maintainer
(dukky), who sets the goals and rules and decides what ships. The earliest versions (March 2026) were
written with OpenAI models through the pi coding agent (the engine's original `id author` read
"pi+chatgpt"); since then nearly all code, experiments and documentation have been written by Anthropic's
Claude models in Claude Code, as the `Co-Authored-By` trailers in the git history record. Every engine
change is accepted or rejected by statistical game testing (SPRT) on GitHub Actions, not by review alone,
and the engine's strength numbers come from games against independently rated engines.

## Download and run

Binaries are on the [releases page](https://github.com/dukky/rustfish/releases), named
`<name>-<version>-<os>-<tier>`. The engine speaks UCI: add it to a GUI (Cute Chess, Arena, Banksia,
En Croissant, ...) as a UCI engine. It has no window of its own.

| Your machine | File |
|---|---|
| Windows / Linux PC with AVX2 (Intel 2013+ Core, AMD Ryzen; most PCs) | `windows-x86-64-v3.exe` / `linux-x86-64-v3` |
| Older x86-64 PC without AVX2 (or v3 will not start) | `windows-x86-64-v2.exe` / `linux-x86-64-v2` |
| Mac with Apple Silicon (M1 and later) | `macos-arm64` |
| Intel Mac | `macos-x86-64` |
| Linux on ARM64, 64-bit OS (Raspberry Pi 4/5, Graviton, Ampere) | `linux-aarch64` |

There is no separate AVX-512 build: the `v3` binary detects AVX-512 and VNNI (including the 256-bit
AVX-VNNI of Intel 12th gen and later) at startup and uses them when the CPU has them, for example Intel
Ice/Tiger/Rocket Lake and Xeon Scalable, AMD Zen 4/5.
`bench` prints the kernel in use (`NNUE SIMD`).

How to tell what your CPU has:
- **Windows:** find the model in Settings > System > About (or PowerShell
  `(Get-CimInstance Win32_Processor).Name`). Core i3/i5/i7/i9 4th generation (Haswell) or newer and
  every AMD Ryzen have AVX2; some Pentium/Celeron/Atom chips do not. For certainty, Sysinternals
  `coreinfo -f` lists `AVX2` and `AVX-512` with a `*` when present.
- **Linux:** `grep -o -w -E 'avx2|avx512bw|avx512_vnni' /proc/cpuinfo | sort -u`.
- **macOS:** `uname -m` prints `arm64` (Apple Silicon) or `x86_64` (Intel).

First start: on Linux and macOS `chmod +x` the file. The binaries are not code-signed, so macOS may
refuse to open a download until you run `xattr -d com.apple.quarantine <file>`, and Windows SmartScreen
may ask you to confirm ("More info", "Run anyway").

Main UCI options:

| Option | Default | Notes |
|---|---|---|
| `Hash` | 64 | transposition table in MB (1-2048); 256 or more for long games |
| `Threads` | 1 | search threads (Lazy SMP); rating lists usually test with 1 |
| `SyzygyPath` | empty | Syzygy tablebase folder(s), separated by `;` on Windows and `:` elsewhere |
| `Move Overhead` | 10 | ms kept back per move; raise to 50-100 if it loses on time (slow GUI, online play) |
| `EvalFile` | empty | load another net; empty means the net built into the binary |

Recommended GUI settings: protocol UCI; set `Hash` and `Threads` to taste and leave the other options
(including the search tuning ones) at their defaults; use the GUI's opening book (`OwnBook` is off by
default); pondering is not supported. To check a download, type `bench` in a console: the node count
must match the release notes.

On Linux, the engine asks for transparent huge pages for its big tables, which is worth several percent
of speed. It only gets them if `/sys/kernel/mm/transparent_hugepage/enabled` shows `[madvise]` (the
usual default) or `[always]`.

### Build from source

Needs only a Rust toolchain (no other dependencies):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release   # tuned for this CPU
./target/release/rustduck                                # UCI engine
printf 'bench\nquit\n' | ./target/release/rustduck
```

`target-cpu=native` matters on x86-64: without it the default target lacks POPCNT and AVX2. On Apple
Silicon a plain `cargo build --release` is just as fast.
