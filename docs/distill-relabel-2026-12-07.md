# Teacher-eval relabel / distillation pipeline — 7 December 2026

Status: research branch `research/distill-relabel`. This is a pipeline probe, not a strength result.

## What it adds

`tools/nnue-trainer` now has a `relabel` command:

```bash
nnue-trainer relabel --net TEACHER --buckets 8 --king-buckets kb16m \
    --data input.rfp --out relabelled.bin [--n N]
```

It decodes each 32-byte record, evaluates it with the teacher net, converts the
teacher's side-to-move eval to White POV, and replaces the record's score. The
result and side-to-move fields are preserved. The output is a 32-byte `.bin`;
pack it when the streaming loader is wanted.

This is the first stage of teacher-student distillation: the student can train
on teacher eval instead of the original game score.

## Smoke tests

**Endgame sample:** 4,999 three-to-five-piece FENs from
`tests/data/syzygy_oracle.txt`, teacher = current H1024. H256 student,
5 epochs, `lambda=0`:

- val loss 0.1656 → 0.0802;
- held-out `scalecheck`: slope 3.17, r 0.725.

**Real sample:** first 100,000 positions from
`out-12345.rfp`, teacher = current H1024. H512 student, 90k train / 10k val,
3 epochs, `lambda=0`:

- start val loss 0.0736 → best 0.0657 (epoch 2); epoch 3 overfits
  (train 0.0052, val 0.0664);
- held-out `scalecheck`: slope 0.973, r 0.4185; mean teacher score 506 cp,
  mean student eval 235 cp.
- H768 on the same sample, 3 epochs: best val 0.0675, slope 0.9495, r 0.4040.
  The wider student did not help at 90k training positions; both are
  sample-limited.

**500k real sample:** first 550k positions from `out-12345.rfp` teacher-labelled,
500k train / 50k val. H512 student, 8 epochs, `lambda=0.5` (teacher score +
original WDL):

- best val loss 0.0688 (epoch 7), start 0.0920;
- held-out `scalecheck`: slope 0.892, r 0.601;
- equal-node diagnostic vs the current H1024 champion at 20k nodes:
  **the H512 student lost all 80 games**. That is not a borderline result —
  the student is not a candidate, regardless of its validation loss.

The 500k student improved correlation over the 90k run but is still far from
usable in play. The train loss collapsed to 0.0008 while val stayed at 0.069,
so it is memorising the sample rather than learning a general evaluator.

The slope is near 1 on the real sample, which is the useful part: the teacher
labels have the right scale. Correlation and absolute eval are still poor with
500k positions and a short CPU recipe.

## What this does not show

- It does not show an Elo gain. A distilled student must be embedded, shape-
  checked, and gated at equal time; the smoke nets are far too small/undertrained.
- It does not replace T80 training. Teacher eval labels are complementary:
  use them for the student's output layer / fine-tune, keep the game data for
  coverage.
- The teacher eval is the current H1024 net, not a stronger teacher. A better
  teacher (H1536 or a wider search) would raise the ceiling.

## Next

1. Run `relabel` on a large held-out sample on the desktop, not on the gateway.
2. Train H512/H768 students with a mixed loss: teacher eval + WDL/result, not
   eval alone.
3. Embed the student with the current pairwise head and gate it at equal time
   on AVX2 and AVX512 hardware.
4. Keep the current H1024 net as the champion until the student actually wins
   a gate.
