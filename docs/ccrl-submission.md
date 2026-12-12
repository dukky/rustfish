# CCRL submission

What CCRL testers need from the engine (Rustduck; crate and binary
`rustduck`, repository `dukky/rustduck`, formerly `dukky/rustfish`), how to cut a release that gives it to
them, and what is left before submitting. Updated 12 Dec 2026.

**Release plan (owner, 11 Dec):** the first public release is **Rustduck 1.0**,
released at its current strength on Sunday 13 Dec 2026 (the earlier ~3700 gate
is dropped). Release candidate (fill in at the freeze; the only placeholders in
this file): commit `{{RC_SHA}}`, ladder **{{LADDER}}** (95% interval
{{LADDER_CI}}; self-tested, CCRL Blitz scale, not an official CCRL rating),
bench `{{BENCH}}`.

## What testers need
CCRL testers mostly run Windows GUIs (Cute Chess, Arena, Banksia) and download
binaries; few build from source. A submission should point them at one page:

- **Release page:** `https://github.com/dukky/rustduck/releases/latest` (each
  tag `v*` produces one; see below).
- **Binaries** attached to every release (built by
  `.github/workflows/release.yml`):

  | File (`<name>-<version>-...`) | Platform | CPU requirement |
  |---|---|---|
  | `windows-x86-64-v3.exe` | Windows | AVX2/BMI2 (Haswell, Zen 1 or newer) |
  | `windows-x86-64-v2.exe` | Windows | POPCNT/SSE4.2 (most CPUs since 2009) |
  | `linux-x86-64-v3` | Linux | AVX2/BMI2 |
  | `linux-x86-64-v2` | Linux | POPCNT/SSE4.2 |
  | `linux-aarch64` | Linux ARM64 | none |
  | `macos-arm64` | macOS, Apple Silicon | none |
  | `macos-x86-64` | macOS, Intel | AVX2 (every Mac on a supported macOS) |

  `<name>` is Cargo.toml's package name. Testers should prefer `v3`, falling
  back to `v2` if it will not start. AVX-512/VNNI kernels are chosen at
  runtime, so there is no separate AVX-512 binary. The UCI loop runs on an
  8 MB-stack thread (Windows gives the main thread only 1 MB); the Windows
  builds are also linked with `/STACK:8388608`.
- **Bench signature:** the release notes list the `bench` node count of each
  binary. All binaries should report the same count; a tester can type
  `bench` in a console to check that a download is the right build.

### UCI behaviour (as of this branch, read from `src/main.rs`, `src/uci.rs`, `src/search.rs`)
- `id name Rustduck <major.minor>` (e.g. `Rustduck 1.0`; the full
  `x.y.z` only when the patch is not 0), `id author dukky`. The version comes
  from Cargo.toml.
- Single thread by default (`Threads` default 1). CCRL runs most lists at one
  thread, so nothing needs setting.
- `go` supports `wtime/btime/winc/binc/movestogo`, `movetime`, `depth`,
  `nodes` and `infinite`.
- `stop` works: stdin is read on its own thread (`spawn_input_reader` in
  `src/uci.rs`), which flags the running search to stop. The search checks the
  flag and answers with `bestmove`. `go infinite` searches until `stop`.
  `isready` is answered during a search, too.
- No pondering (no `Ponder` option). CCRL usually tests with ponder off.

### UCI options
| Option | Type | Default | Notes for testers |
|---|---|---|---|
| `Hash` | spin 1-2048 | 64 | TT size in MB; testers set their standard size |
| `Threads` | spin 1-32 | 1 | |
| `Clear Hash` | button | | |
| `Move Overhead` | spin 0-5000 | 10 | ms kept back per move for GUI/network lag |
| `OwnBook` | check | false | built-in opening book; off by default, as CCRL expects |
| `BookStyle` | combo `normal`/`grinder`/`chaos` | normal | only matters with OwnBook on |
| `BookFile` | string | empty | external book path |
| `EvalFile` | string | empty | load a net file instead of the embedded one; leave empty |
| `UseNNUE` | check | true | off = hand-crafted eval (much weaker); leave on |
| `SyzygyPath` | string | empty | Syzygy 3-4-5(-6-7) tablebase directory; optional |
| `SyzygyProbeLimit` | spin 0-7 | 5 | max pieces to probe |

Search and time-management tuning options (`FutilityMarginD1..D2`,
`ReverseFutilityMarginD1..D3`, `Null*`, `Threat*`, `Lmp*`, `Lmr*`,
`SeNegativeExtension`, `NodeTm*`, `Rule50Div` and the `src/tunables.rs`
set) are **not listed** in release builds (3 Dec), so GUIs show only the 11
options above. `setoption` still accepts them in every build; SPSA builds
(`cargo build --features tune`) list them.

`OwnBook` defaults to off and the `uci` output says so (fixed in
`1b3d81d`, 2026-11-10), so testers need not change anything.

## How CCRL normalises time, and our ladder's `normalise`
- CCRL Blitz is "2'+1" on an Intel i7-4770k". Testers use the Stockfish 10
  `bench` to find their machine's equivalent time control. Hash is 128 or
  256 MB, ponder is off, and 4-6 piece tablebases are used
  (https://computerchess.org.uk/ccrl/404/about.html).
- CCRL publishes no official reference speed. A CCRL member posted 1,917,886
  nps (bench 3939338) for an i7-4770k; another tester's i7-2600k gave
  1,308,750 nps. CCRL stopped using the Crafty bench
  (https://talkchess.com/viewtopic.php?p=918869). Nothing public says whether
  testers bench with the machine idle or loaded, or how many games they run
  at once per machine.
- Our CI plays raw wall-clock time controls on 4-vCPU GitHub runners. The CPU
  varies by job: EPYC 7763, 9V74 and 9V45, Xeon 8370C and 8573C. Each runner
  plays `nproc` = 4 games at once.
- Every game workflow (ladder, SPRT, SPSA, peer match) now writes a runner
  profile to each shard's job summary and `runner-*.json`
  (`scripts/runner_profile.py`). The profile has the CPU, the L3 that lscpu
  reports (the VM's view), the concurrency, the L3 per concurrent game, and a
  rustduck `bench` run alone and under full load.
- `ccrl-ladder.yml -f normalise=ccrl` builds Stockfish 10 (sf_10 tag, bmi2) on
  each shard. It takes the median of 3 single-threaded benches, then scales
  the clock by factor = 1917886 / measured nps. For example, 120+1 becomes
  `120f+1f`. `normalise=loaded` instead uses the mean nps of `nproc`
  simultaneous benches, which includes contention for shared L3 and memory.
  The factor goes into the job summary and `runners.json`, and the ladder log
  row records `normalise` and `tc_factor_mean`. The default (`off`) is
  unchanged.
- SPRTs: keep raw time controls and only log the runner profile. Both engines
  in an SPRT share each runner, so runner speed does not bias the comparison.
  Scaling would make the time control differ between shards and waves, and
  would break comparisons with past SPRT results. The exception is changes that
  trade speed for knowledge, such as net size: check those per CPU model using
  the logged `runner-*.json`.

## Cutting a release
1. Make sure `main` is green (CI) and the commit you want is on it.
2. Tag it and push the tag:
   ```bash
   git tag v1.0
   git push origin v1.0
   ```
3. The `Release` workflow builds the seven binaries and smoke-tests each:
   `uci` (CRLF input), `go depth 8`, `perfttest`, and `scripts/check_bench.py`
   (the `bench` count must equal the newest `Bench:` trailer). It then
   **drafts** the GitHub release `v1.0` with the binaries, `SHA256SUMS` and
   the bench counts in the notes. Nothing is published: review the draft on
   the releases page and press "Publish". If any build or smoke test fails,
   no draft is created. Fix it, delete the tag
   (`git push --delete origin v1.0 && git tag -d v1.0`) and tag again.

To test the workflow without a release, run it by hand from the Actions tab
(or `gh workflow run release.yml --ref <branch>`; `-f version=...` sets the
file names, `-f measure_tiers=true` also times an x86-64-v4 build against v3
on AVX-512 runners). In that mode it uploads the binaries as workflow
artifacts only. It creates no release and no tag.

## Status of the release checklist (12 Dec)

Done:
- **Licence:** Apache-2.0 (`LICENSE`, Cargo `license`), `CREDITS.md`, README
  licence and AI-disclosure sections (27 Nov).
- **Identity:** `Rustduck <version>` / `dukky` (27 Nov; short version 3 Dec).
- **Binaries:** `release.yml`, seven builds, drafts only (27 Nov); ship
  unsigned (owner), README covers SmartScreen/Gatekeeper.
- **OwnBook** off by default; `stop` / `go infinite` implemented.
- **Tuning options hidden** from GUIs (3 Dec).
- **Rename** `rustfish` -> `rustduck`: crate, binary, scripts, CI and docs
  merged 11 Dec; GitHub repository renamed to `dukky/rustduck`; machine paths
  moved 12 Dec (`docs/rename-rustduck.md`). Still named rustfish: the Lichess
  bot's Dokku app and account (owner decision).
- **Provenance:** the TT and singular-extension values that matched a public
  engine were replaced or re-measured in our own grids and SPSA; everything
  merged up to 12 Dec is recorded in `docs/provenance-review.md`, which keeps
  its open items (one value kept after measurement that still matches
  Stockfish's, untuned literals, LTC checks pending) listed as open.
- **Data notice:** the released net uses Lc0 T80 data; the ODbL Produced Work
  notice is in `CREDITS.md`, the README and the release notes, which do not
  say "from scratch".

Before tagging 1.0:
1. **Freeze** at the release candidate and run the release-candidate ladder on
   that exact commit; fill in the placeholders above, in the README and in
   `docs/release-notes-1.0.md`.
2. **Version:** Cargo.toml `version = "1.0.0"` in the release commit (prints
   `Rustduck 1.0`); tag `v1.0`.
3. **Checks:** `cargo test` and the script tests; a `release.yml` dry run
   (`gh workflow run release.yml --ref main -f version=1.0-rc`); a Windows GUI
   check with the downloaded `.exe` (Cute Chess analysis = `go infinite` +
   `stop`; owner, on the desktop); CCRL-style time controls (40/15 repeating
   with `movestogo`) and a 4-thread game run (CCRL also has 4CPU lists).
   One thread is the rated configuration.
4. **Submit:** a post to the CCRL testers with the release link and bench
   signature (owner).

## Open items for the owner (historical, 10 Nov; all settled, see the status above)
1. **Licence.** The repo has no `LICENSE` file. CCRL and most testers expect
   an open-source licence before they distribute or list an engine (MIT or
   GPL-3.0 are the usual choices). Add one before the first release.
2. **Engine identity.** `id name Rustfish ZeroDep` / `id author pi+chatgpt`
   (`src/main.rs`, the `uci` handler) is what appears on the rating list. Pick
   the final name, author string and a version number (for example
   `id name <name> 1.0`). CCRL lists engines by name plus version, and the
   current string has no version. `Cargo.toml` is still `0.1.0`.
3. ~~**OwnBook default.**~~ Done: off by default and advertised as
   `default false` (`1b3d81d`).
4. **Exposed tuning options.** The 22 search-tuning options show up in
   every GUI's engine dialog. Consider hiding them in release builds or
   removing them, so testers don't change them by accident.
5. **stop / go infinite.** Already implemented on `main` (see above); nothing
   to decide. Just check it once in a Windows GUI (Cute Chess "analyze" mode
   uses `go infinite` + `stop`) with the downloaded `.exe`.
