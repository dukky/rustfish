# CUDA trainer speed, 4 Dec 2026

Goal (owner): the gen-14 final stage (68B samples, ~12.6 h at ~1.5M
samples/s on the GTX 1080 Ti at the 150 W cap) toward 5 h (~3.8M/s).
Result: **+11% on the final stage and +10% on the plain stage, all
byte-identical** (branch `trainer-speed`). The 5 h target is not reachable
with exact changes on this GPU: the remaining time is spread over kernels
that are at or near a hardware bound (below). The projected final stage
is **~11.2-11.3 h** instead of ~12.6 h.

Binary: `~/rustfish-data/bin/nnue-trainer-cuda-speed` on the desktop
(built from `trainer-speed` ee76631 with `--features h1-32`, as cap32;
`RUSTFLAGS="-C target-cpu=native"`). It is a drop-in for
`nnue-trainer-cuda-cap32`: same command line, same nets bit for bit, so
no command-line change is needed.

## Setup

- GTX 1080 Ti, 150 W cap (owner setting, unchanged), SM clock ~1.5 GHz
  power-limited. Desktop datagen running on the CPU throughout (same for
  both arms).
- Final-stage shape: `--hidden 1024 --buckets 8 --half --head pairwise
  --king-buckets kb16m --factorise --init gen13/m1.bin --lr 2e-4 --lr-end
  1e-6 --threads 2 --seed 1`, H1 32 build, batch 16384, streaming loader
  (4 ci9 .rfp files, `--shuffle-buffer 4194304 --stream-stride 4
  --loader-threads 0`). Plain stage: the same without king buckets and
  factoriser, from scratch, `--lr 1e-3`.
- Timing: `NNUE_CUDA_PROF=1` (existing per-kernel cudaEvent timing, zero
  cost when off), which now also prints the steady-state wall time per
  batch (first commit). 300 batches per run; baseline (`origin/main`
  04f6e30 + the profiler commit) and candidate interleaved, two rounds.
  Scripts: `~/agent-runs/trainer-speed/bench.sh`, `exact.sh`.

## Profile before / after (ms per batch of 16384)

Final stage (mean of two interleaved rounds; round-to-round spread
<= 0.08 ms wall):

| kernel | before | after | traffic (model) | note |
|---|---|---|---|---|
| forward (FT, fp16 rows) | 2.23 | 2.23 | ~2 GB L2 reads, ~0.13 GB DRAM | L2-bandwidth bound (~0.9 TB/s); same at kb8m (2.18), so no king-bucket locality problem |
| head_forward | 2.47 | 1.88 | ~0.27 GB DRAM (acc in, dacc out) | grouped by output bucket; staging 0.75 / z1 0.37 / L2-L3 0.07 / dacc 0.78 before the last commit |
| backward_ft | 2.11 | 2.11 | ~0.26 GB | 1.25 ms of it is the incidence-list sums (measured by skipping them), probably shared-memory-instruction bound (2 shared loads per incidence; nvcc already unrolls the loop 4-wide) |
| adam_ft | 1.63 | 1.29 | ~0.43 GB DRAM | ~340 GB/s of 484 peak |
| backward_rest | 0.81 | 0.81 | ~0.26 GB DRAM (acc + dacc) | ~320 GB/s |
| head_w1 (backward_head_w1) | 0.72 | 0.55 | ~0.08 GB | |
| reduce_head | 0.23 | 0.23 | ~0.07 GB | |
| head_small, plan_csr, quant_w1, reduce_rest, adam_flat, loss copy | 0.36 | 0.36 | | |
| **GPU total** | **10.55** | **9.46** | | |
| **wall** | **10.81** | **9.74** | | **1.516M -> 1.682M samples/s (+11.0%)** |

Host prep (decode + sorts, `--threads 2`) 1.2-1.4 ms per batch, hidden
under the GPU's batch (host wait ~8.4 ms): the feed is not the limit.

Plain stage: GPU 8.97 -> 8.17, wall 9.22 -> 8.41 ms/batch (+9.6%);
head_forward 2.52 -> 1.90, head_w1 0.72 -> 0.56, the rest unchanged.

Without profiling events (1500 batches, epoch line incl. loader fill and
export, two rounds): 1.406M / 1.406M -> 1.576M / 1.564M samples/s (+12%).

Projected final stage (68B samples): 12.6 h -> ~11.3 h (production ran
1.438M/s at baseline, 0.95x the profiler wall rate; the same factor gives
~1.60M/s after).

## Commits (all byte-identical)

| commit | change | exactness evidence |
|---|---|---|
| be8ab2b | `NNUE_CUDA_PROF` prints steady-state wall ms/batch | profiling only |
| 4175b29 | `head_forward_g`: pairwise heads (H % 512 == 0) run a block per group of up to 4 samples of one output bucket, so W1 is read once per group; the head inputs for `backward_head_w1` stored as bytes (pw_in * PW_QX is an integer 0..127) and mapped back through a table of n / PW_QX. `NNUE_CUDA_NO_HG=1` keeps the old kernel | final + plain stage, 4 x 50 batches: loss lines and all nets + checkpoint `cmp`-equal vs origin/main; `NNUE_CUDA_NO_HG=1` also equal |
| 40740e7 | `adam_ft_s`: the per-element bucket gradients in shared memory instead of a local-memory `gb[64]` (kb <= 32). `NNUE_CUDA_NO_ADAMS=1` keeps the old kernel | final (`--half` and f32) + plain: all equal |
| ee76631 | head_forward_g reads each head input once for all its W1 rows; backward_head_w1 reads dz1 as 16-byte broadcasts | final + plain: all equal |
| deliverable binary | `nnue-trainer-cuda-speed` | final stage 4 x 250 batches (16.4M samples, `--keep-best`): loss lines and all 6 files equal vs origin/main |

No commit changes the numerics, so none needs a flag or a loss A/B; the
toggles are kept for regression checks only.

## Tried and dropped (all byte-identical, just not faster)

- `backward_ft` inner loop unrolled 4x by hand: 2.10 -> 2.73 ms; two
  feature lists walked side by side: 2.14; 4-byte-aligned incidence lists
  read a word (4 offsets) at a time: 2.61 (2.96 with the feature loop not
  unrolled). The SASS shows nvcc already unrolls the original loop 4-wide;
  the hand versions only grow the 24x-unrolled code.
- Forward with 8 columns per thread (16-byte fp16 row loads, the output
  sum tree mapped exactly): 2.19 vs 2.21 ms, noise. The forward is
  L2-bandwidth bound.
- `head_forward_g` with 8 samples per group: 2.64 ms (vs 1.96 at 4);
  explicit load batching in its staging and dacc phases: 1.945 vs 1.96.
- More host threads: `--threads` 1 / 2 / 4 give the same wall time
  (9.81 / 9.90 / 9.95 ms, GPU-bound; host prep 2.5 / 1.6 / 1.2 ms). Keep
  `--threads 2`. The loader is not on the critical path at this speed
  (production showed its thread at ~44% + 12% at 1.44M/s, so ~50-60% at
  1.6M/s); `--loader-threads N` produces the same stream (stream.rs test)
  and is the knob if it ever becomes the limit.

## Left on the table (estimates, none measured)

| idea | est. gain | exact? |
|---|---|---|
| Head gradient chunks of 1024 samples instead of 256 (fewer `ph` partials: head_w1 + reduce_head) | ~0.3 ms (3%) | no: fp32 summation order; flag + loss A/B |
| Batch 32768 (amortises adam_ft and the other per-batch kernels, ~1.5 ms) | ~7% | no: recipe change (lr / steps) |
| Lazy Adam on FT rows a batch does not touch | <= 0.6 ms (6%), likely much less at kb16 (most rows are touched per batch) | no: changes the optimiser |
| fp16 (scaled) storage of acc / dacc (halves ~0.77 GB/batch of DRAM traffic across head_forward, backward_rest, backward_ft) | ~1 ms (10%) | no; dacc values ~1e-4..1e-6 would hit fp16 subnormals without scaling |
| One backward_ft block per king bucket (sums its items in order: exact), fewer `part` slices | ~0.1-0.2 ms | yes |
| Fusing forward + head forward (acc not written and re-read) | ~0.5 ms, but the README measured the split as faster for occupancy | yes |

Even all of these together (~1.3-1.4x) leave the final stage at ~8 h on
this GPU at 150 W. The forward (fp16 FT row gathers from L2) and the FT
backward are each ~2.1-2.2 ms of the 9.7 ms and close to their bounds;
5 h needs a faster GPU, fewer samples per stage, or a cheaper net shape.
