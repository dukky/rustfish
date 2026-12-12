# Rename: rustfish -> Rustduck

The engine is released as **Rustduck** (the name Rustfish is already used by
another engine, syzygy1/Rustfish). The UCI `id name` has said `Rustduck
<version>` since e99d8ce; this change renames the rest of the product and
keeps every machine path and running job working.

Rule: **product names change, machine paths do not.**

Status (12 Dec 2026): done. The rename merged on 11 Dec (`d747648`), the GitHub repository is
`dukky/rustduck` and machine paths moved on 12 Dec. The checklists below are kept as the historical
record of how it was done.

## What changed (merged 11 Dec from branch `release-rename-rustduck`)

| Area | Change | Compatibility |
|---|---|---|
| `Cargo.toml` / `Cargo.lock` | package `rustfish` -> `rustduck`, so the binary is `target/release/rustduck` | Bench and eval identical (the package name does not reach the search). Version stays `0.1.0`: set `1.0.0` in the release commit (prints `Rustduck 1.0`). |
| UCI | unchanged: `id name Rustduck <version>`, `id author dukky` | none needed |
| Env vars (`RUSTFISH_NO_AVX512`, `_NO_VNNI`, `_PW512`, test-only `_HEAD_FIXTURE`, `_HEAD_NET`, `_PERM_*`, `_MB_HOT`, `_DUMP_OUT`, `_MOVEGEN_FENS`, `_SYZYGY_TEST_PATH`) | read as `RUSTDUCK_*` first (`env_var()` in `src/main.rs`) | old `RUSTFISH_*` names still work, for one release |
| Workflows `sprt`, `spsa`, `peer-match`, `ccrl-ladder`, `datagen` | read the binary name from the built tree's `Cargo.toml` before copying it | branches and refs from before the rename (binary `rustfish`) still build and play; all workflows are dispatched on `main`, so this matters from the merge on |
| Workflows `ci`, `pgo-check`, `release` | `target/release/rustduck` (release.yml already took the name from `Cargo.toml`) | they build the pushed commit itself |
| fastchess engine name in the ladder and peer matches | `rustduck` | `ccrl_ladder.py` and `ladder_delta.py` count `rustfish` as the same engine, so old ladder PGNs (`ladder_recompute.py`) still parse; test added |
| `scripts/queue.py`, `scripts/check_bench.py` | binary path from the checkout's `Cargo.toml` (`engine_bin()`) | candidates are rebased onto main before the build, but the `.main-build` worktree and replays also work across the rename |
| `scripts/netloop.py` | engine path from the embed worktree's `Cargo.toml` | works for either name |
| `scripts/gauntlet.py` | `--rustduck` / `--rustduck-option`; default `./target/release/rustduck` | `--rustfish` and `--rustfish-option` kept as aliases |
| `scripts/bench.py`, `freeze.py`, `test_change.py`, `head_check.py`, `build-pgo.sh`, `pgo-compare.sh`, `diag/epd_depth.py` | default path / name `rustduck` | frozen binaries already in `bin/` keep their `rustfish_*` names; `laptop_status.py` matches both `bin/rustfish-*` and `bin/rustduck-*` |
| Lichess bot image (`deploy/lichess-bot/`) | builds `target/release/rustduck`, engine file `engines/rustduck`, `config.yml` name `rustduck` | self-contained in the image |
| Dashboard (`deploy/dashboard/`) | page title and heading "Rustduck progress" | URL, Dokku app and HTTP User-Agent (`rustfish-dashboard`, sent to Lichess) unchanged |
| Docs | README, AGENTS.md, CREDITS.md, `docs/development.md`, `handoff.md`, `standing-rules.md`, `nnue.md`, `syzygy-format.md`, `ccrl-submission.md`, `desktop-9600x-setup.md`, trainer comments | dated reports (`docs/*-2026-*.md`, `docs/archive/`), `plan.md` and the logs in `tests/` keep the old name: they record what happened under it |

### Deliberately unchanged

- ~~GitHub repository `dukky/rustfish`~~: renamed to `dukky/rustduck` by the owner; the
  hard-coded references were switched in the same change (`rename-fixups`). Before that:
  GitHub repository `dukky/rustfish` (README links, `netloop.py`, `train_sweep.py`,
  `ladder_recompute.py`, dashboard `REPO`). GitHub redirects after a repo rename,
  but scripts with the name hard-coded should be updated in the same change if
  the owner renames it.
- ~~Machine paths~~: moved on 12 Dec (owner request), each with a compatibility symlink at
  the old path so running jobs, absolute symlinks and old scripts keep working:
  `~/rustfish-data` -> `~/rustduck-data` (laptop and desktop), desktop `~/dev/rustfish` ->
  `~/dev/rustduck`, `~/.config/rustfish` -> `~/.config/rustduck` (both), and the laptop
  LaunchAgent `com.rustfish.laptop-status` -> `com.rustduck.laptop-status`. Machine scripts in
  `~/rustduck-data` and `~/agent-runs` were rewritten to the new paths (originals in
  `~/rustduck-data/pre-rename-scripts-20261212.tar.gz`); references to frozen binaries
  `bin/rustfish-<sha>-native` and to engine trees built before the rename (binary `rustfish`)
  were kept, because those are the real file names. The syzygy test default in `src/syzygy.rs`
  now points at `~/rustduck-data/syzygy` too (release-docs branch, test-only).
- Dokku app `rustfish-bot` and the Lichess account `RustfishBot` still use the old name (owner
  decision pending). The dashboard app is now `rustduck-dash` (renamed 12 Dec, served at
  `rustduck-dash.dev.duk.im`; the old `rustfish-dash.dev.duk.im` address still reaches it).
- The queue's git identity `rustfish-queue` (commits on `queue-state`).
- Internal JSON keys: `rustfish_sha` (peer-match results), `rustfish_nps_*` and
  `rustfish_bench_nodes` (runner profiles), and the `peer-match.yml` input
  `rustfish_ref`, so existing logs, readers and dispatch commands keep working.

## Before merging (historical: done, merged 11 Dec)

- [ ] No CI run live and the merge queue empty (the rename lands between queue items).
- [ ] Branch CI green (build, unit tests, perft, selftest, bench signature).
- [ ] `bench` unchanged: 190018 at the time of writing; recheck after any rebase
      (`python3 scripts/check_bench.py`).
- [ ] Rebase on main; if main touched a workflow, re-grep:
      `git grep -n 'release/rustfish\|engines/rustfish\|name=rustfish' -- .github scripts deploy`
      should print nothing.

## After merging (historical: done 11-12 Dec, kept for reference)

`cargo build` does **not** delete the old `target/release/rustfish`. A machine
that pulls the rename and rebuilds keeps a stale `rustfish` binary next to the
new `rustduck`, and anything still calling `rustfish` silently runs old code.

**Desktop** (`~/dev/rustfish`):
- [ ] `git pull`, `cargo build --release` (with `RUSTFLAGS="-C target-cpu=native"`).
- [ ] Either replace the stale binary with a link, so machine-local scripts keep
      working: `ln -sf rustduck target/release/rustfish`; or remove it and update the
      scripts. Scripts known to call the engine binary: datagen launchers
      (`~/rustfish-data/runlong-*.sh` and similar), GPU job and embed scripts in
      `~/rustfish-data/gpu-jobs/` and `~/rustfish-data/*-embed.sh`, local SPSA/tuning
      launchers, crontab entries. `grep -rl 'release/rustfish' ~/rustfish-data ~/agent-runs`
      lists them.
- [ ] A running `netloop.py auto` loop uses the code it started with: restart it after
      the pull (the new netloop finds either binary name; an old one expects
      `rustfish` and would fail its next embed against renamed main).
- [ ] `RUSTFISH_*` env vars in local scripts keep working; rename them to `RUSTDUCK_*`
      before the next release.

**Laptop** (this repository checkout):
- [ ] Same pull, rebuild and link/remove as the desktop. Jobs already running (for
      example an SPSA using a copied binary) are unaffected until they rebuild.
- [ ] The LaunchAgent and `laptop_status.py` need no change.

**Dokku** (owner):
- [ ] Lichess bot: the next `git push dokku main` builds the new image
      (`engines/rustduck`); no config change needed. Check the first game after deploy.
- [ ] Dashboard: redeploy only for the new title (optional).

**GitHub**:
- [ ] Old `rustfish`-named workflow artifacts stay readable; nothing to migrate.
- [ ] Release: set `version = "1.0.0"` in `Cargo.toml`, tag `v1.0`; `release.yml`
      names files `rustduck-1.0-<os>-<tier>`.

## After the GitHub repository rename (`dukky/rustfish` -> `dukky/rustduck`; done)

GitHub redirects web links, API calls, `gh -R` and git fetch/push from the old name, so nothing
breaks at once; update these so nothing depends on the redirect (it ends if a new repository ever
takes the old name):
- [ ] Laptop and desktop checkouts (and their worktrees, which share the remote):
      `git remote set-url origin https://github.com/dukky/rustduck.git`.
- [ ] `CLAUDE.local.md` on each machine: the SSH push URL for workflow changes becomes
      `git@github.com:dukky/rustduck.git`.
- [ ] Desktop clones outside `~/dev/rustfish` (for example `/tmp/xb-*`, `~/agent-runs/*/repo`):
      same `set-url`, or leave them on the redirect.
- [ ] Dokku: no change; apps build from what is pushed to them (`dokku`/`dokku-dash` remotes point
      at `dev.duk.im`, not GitHub). The dashboard reads `REPO` (default now `dukky/rustduck`); if the
      app sets `REPO` in its config, update it (`ssh dokku@dev.duk.im config:get rustduck-dash REPO`).
- [ ] Old run URLs in `tests/*.jsonl` keep the old name and resolve through the redirect.

## Owner decisions still open

- Rename the Lichess account `RustfishBot` (Lichess allows only case changes, so this
  means a new bot account) and the Dokku app `rustfish-bot`? (The dashboard app and URL are
  already `rustduck-dash`.)
- Remove the `RUSTFISH_*` env var aliases and the `--rustfish` gauntlet flags after 1.0?
