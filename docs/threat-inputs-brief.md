# Threat inputs: agent brief (3 Dec 2026)

Owner, 3 Dec: "Ladder, then threat inputs ... answers by morning, agent time up to then."
This is dropped-item audit row A3 (plan.md), planned since 12 Nov and never picked up.

## Goal

Find out, by the morning of 4 Dec, whether threat inputs make a stronger net at the gen 13 shape.
Gen 13 is H=1024 FT, 16 mirrored king buckets (kb16m), 8 output buckets, a pairwise head with H1 32 and H2 32.

Threat inputs are extra sparse FT inputs: for each piece, which enemy or own pieces attack it, and by what type.
Our net's speed decides the answer as much as its loss does (H1536 lost its STC on NPS), so
measure both.

## Rules (from docs/standing-rules.md; all apply)

- **Independent development.** Other engines are benchmarks only. Never read, port or recall their
  code, feature layouts, formulas or constants. Design the feature set from first principles and
  document the reasoning.
- Work on a branch, never on main. Use `~/rustduck-data/dssh '<cmd>'` for the desktop; on exit 2,
  report the Tailscale link at once.
- Never `rm -rf`, `git checkout --`, `git reset --hard` or `git stash`. Kill only your own PIDs.
- Leave the desktop datagen running (tmux `datagen10`). Never change the GPU power cap (150 W).
- Acceptance is CI only; local games are diagnostics.

## Starting point

The desktop repo `~/dev/rustduck` has a local branch **`cuda-threats`** (9b06583, 12 Nov, never pushed).
It adds `--threats ep` to `tools/nnue-trainer` (`Sample MAXF 64`, `Shape::th/tb`, threat rows after
the king buckets, zero-row `--init` warm start) and to `nnue-trainer-cuda`: about 1,400 lines
across 6 files. It predates the pairwise head, H1 32 and kb16m, and it has no engine side.

1. Read it: what feature set it uses, and whether it is ours (it is, from our own 12 Nov session).
2. Push it as a branch, rebase it onto current main (which has the capacity code: kb16m and H1 32)
   and finish it.

## Steps

1. **Design and doc** (`docs/threat-inputs.md`):
   - the feature set and its count;
   - expected active features per position;
   - the engine update strategy (incremental, or a cheap refresh of the threat part per node) and its cost estimate.
2. **Trainers:** threat features in the CPU and CUDA trainers for the current shape (kb16m, H1 32
   via `--features h1-32`).
   - Gradcheck.
   - CPU vs CUDA agreement on the same run, to about 1e-6 val loss.
   - Training throughput on the 1080 Ti.
3. **Engine:** threat features behind the net format. Required checks:
   - an old net must still load and give identical bench;
   - `head_check.py` fixture agreement with the trainer;
   - perft, selftest and `cargo test`.
4. **Reduced-scale arm on the desktop GPU.** Copy the `gpu-jobs/ablate10.sh` recipe: 94 files,
   `--epoch-size 1500000000`, val-g12, seed 1, H1 32, kb16m final.
   - The arm is a full chain with threats: plain 10, then m1 1, then kb16m final 4.
   - The control, **ctl13** (`gpu-jobs/ablate10.sh`, started 3 Dec 20:05, about 1.2 h), is the gen 13
     shape without threats.
   - Wait for ctl13 to finish before starting the arm.
   - Compare best-scale val-g12, val-g11 and valL1008.
5. **Speed:** measure the NPS ratio of threats against the gen 13 shape with the same net size.
   - Use `speed-compare` on the `speed-diag` branch (edit `scripts/speed-compare.env`).
   - The desktop and laptop are busy, so their NPS numbers are not valid.
6. **Games**, if there is time: a fixed-node SPRT of the arm against ctl13 (200k nodes,
   `~/agent-runs/localtest/run-nodes.sh` on the desktop or `~/rustduck-data/local-kit/fixednodes.sh`
   on the laptop), and ideally an STC on CI against an equally trained control (`ci.py sprt --base`).

## Report (by about 08:00, 4 Dec)

- The feature design.
- Val losses against ctl13.
- The NPS ratio.
- Any game results.
- A recommendation: gen 14 with threats or not, and the expected gain net of the speed cost.

Update plan.md's top state section and the dropped-item audit row A3.
