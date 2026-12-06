# Standing rules

Rules the owner has set over the project's life. They apply to every session
and agent on any machine: a laptop session, a desktop session, a cloud
routine or a subagent. `plan.md` says what to work on; this file says how.
Machine-specific details (hostnames, paths, how to reach a machine) are not
kept here: each machine has a gitignored `CLAUDE.local.md` for those.

## Engine identity
- **Training data (owner, 2026-12-05):** rustfish's own self-play plus Lc0
  test80 (T80) data. T80 is ODbL 1.0 / DbCL 1.0: keep the notice in
  CREDITS.md and README, and release notes must not say "from scratch". Never
  train on the held-out T80 March 2024 month. (Was "own data only" from
  2026-11-12 until T80 won its tests.)
- **Independent development.** Other engines are opponents and benchmarks
  (matches, NPS, nodes-to-depth) and a source of broad, publicly described
  ideas ("more aggressive LMR", "pawn history"). Never read, port or recall
  another engine's code, formulas, tables or tuned constants, and never ask an
  agent to. Find our weaknesses with our own instrumentation; design and tune
  our own fixes.

## Prioritisation (owner, 2026-12-06)
- **Choose work by expected Elo per hour of the binding resource.** Today
  that is GPU hours first, then CI (one LTC lane), then agent tokens; local
  CPU is rarely binding. The owner should not have to be the audit.
- **Resource check at every milestone or wake-up:** for the desktop GPU, CI,
  desktop CPU and laptop CPU, know the current job, its ETA and expected Elo,
  and the next job already chained behind it. A resource idle for more than
  ~15 minutes needs a stated reason (owner using the PC, nothing worth
  running), recorded in plan.md's "Resources now" table.
  Check measured load too, not just the job list (`loadavg` vs cores,
  `nvidia-smi`, `df -h`): a machine above ~1.2x its cores, or a disk under
  20 GB free, is fixed or justified like idle time (6 Dec: the laptop ran three
  game jobs at 2.6x load, and an agent filled the desktop disk).
- **Audit the pipeline, not just the jobs (weekly, and whenever a result
  feels slow):** for each loop (search change -> merge, net idea -> trained
  net, change -> measured strength) write down its latency and precision, the
  floor statistics and hardware allow, and the biggest gap between them. The
  queue, ladder and training recipe are inherited designs; the Elo-per-hour
  rule applies to them too. (6 Dec: STC-merge + LTC-verify and paired delta
  ladders were knowable weeks earlier and only came up when the owner asked.)
- **Agent briefs carry resource caps:** threads per machine, a disk budget
  (and "delete your scratch outputs by exact name after each run"), and a
  token cap; agents check `df` and load before starting anything long.
- **Challenge before committing more than ~2 hours** of GPU, CI or CPU: name
  the best alternative and why this beats it. Re-test inherited assumptions
  (training recipe, gate time control, game caps, data mix) at least once per
  net generation instead of carrying them forward. On the owner's laptop a
  Claude Code hook (`scripts/hooks/commit_check.py`, wired in the gitignored
  `.claude/settings.local.json`) denies such commands until they carry a
  `# commit-check: <value, hours, best alternative>` comment.
- **Fastest-path timelines:** with every ETA, also give the fastest feasible
  path and its cost (power cap, rented GPU, preempting a queue item).
- **Clearly positive results merge** (cap rule, `docs/development.md`):
  borderline ones go into stacks rather than being retested alone.

## Evidence
- **Measure, don't guess.** Back every choice, including infrastructure
  (threads, machine splits, power limits), with a controlled measurement:
  one variable, interleaved runs, noted spread, a no-op/dummy control.
- **Flag confounds** before drawing conclusions (different machine, trainer,
  load, base commit).
- **One confounded run is a hypothesis, not a verdict.** Label conclusions
  with their evidence strength; one-run negatives are "inconclusive", not
  "dead". Do not drop a line of work until a controlled test says so.
- **Acceptance comes only from the GitHub SPRT** (merge queue or
  `scripts/ci.py sprt`). Local games, loss numbers and node counts screen;
  they never accept.
- **Absolute strength comes only from the CCRL ladder**, with anchors on both
  sides of rustfish (none scored above ~75%). Ladders on a set mostly below us
  read high.
- **Before any hand-dispatched CI run,** compare its settings (anchors, games,
  TC, bounds, base ref) with the last comparable run, check the job list
  within minutes of starting it, and fix stale defaults at their source.
- **Validation sets:** each net generation gets a fresh held-out set from the
  newest datagen of the current main (never in any pool); see
  `docs/nnue-experiments.md`.

## Keeping state current
- `plan.md` is the source of truth for every session. Update it in the same
  turn a result lands or the direction changes (small edit, commit, push);
  retire stale rows at once.
- Update `README.md` (strength, targets, engine row) in the same commit as
  every ladder, architecture change or data-size change.
- Every deferred action needs an armed trigger (a watcher, a scheduled job, or
  a row in plan.md's deferred-actions table with its trigger).

## Compute
- GitHub Actions is for testing only (SPRTs, ladders, peer matches), never
  bulk datagen or training.
- Own-data datagen is no longer the main data source (T80 accepted 5 Dec);
  restart it only if a test shows own data still adds Elo on top of T80.
- **GPU power cap:** long training runs only at the owner-set cap (150 W
  from 2026-11-24; 125 W before). A reboot resets it to the default ~275 W;
  the owner sets it by hand. Never change the power limit
  yourself. At the default (uncapped) limit, short experiments only.
- Cancelling CI runs and killing owner-started GPU jobs need the owner's OK.
- The owner's laptop may be in use or asleep: no measurement runs there
  unless the owner says it is free.
- Don't redeploy the Lichess bot without being asked.

## Working safely
- Scratch work and git worktrees go in a scratch directory, never inside the
  repo checkout; never `rm -rf`, `git checkout --`, `git reset --hard`,
  `git stash`, or shell redirects into the repo.
- Delete only explicitly named files (`unlink <file>` or `rm <file>` with a
  full name), never globbed or variable-built `rm` patterns, and only after
  checking what they are (e.g. a packed copy verified position for position).
- Kill only your own processes, by PID, never `pkill -f <pattern>` on a
  shared machine.
- Subagents and outside agents work on branches and report; only the
  coordinating session (or the owner) adds items to the merge queue. The
  queue's `speedup` mode merges anything bench-identical, including docs and
  tools, so nothing goes there without review (25 Nov: a non-stdlib Python
  prototype reached main that way and was reverted).
- Usage: heavy agent fan-out only when the owner asks for it; prefer work that
  runs without tokens (the queue, datagen, training).
- **Search changes are accepted at long TC (owner, 26 Nov):** queue search/eval-behaviour changes as `:ltc` (60+0.6, [0, 5]); `:stc` only as an optional quick screen before it. Reason: three ladders in a row showed STC self-play gains (+9.4, +5.7, ...) not reaching the 120+1 ladder. Bench-identical speedups stay `:speedup`; nets keep net-gate then LTC.
- **Clean-room rule (owner, 26 Nov, after an external provenance audit):** any code an audit flags as close to another engine's implementation is rewritten clean-room: a behavioural spec written without looking at the flagged code, implemented by an agent that may not read the flagged code, its history, other engines' code or web implementations; the old code is deleted only after the new one is written and tested. Ideas and published algorithms are credited in comments (credit the idea, never copy code).
