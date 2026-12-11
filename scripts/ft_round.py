#!/usr/bin/env python3
"""Round a net's feature-transformer weights to multiples of 4 (|w/4| <= 127),
so the engine stores them as i8 rows of w/4 (FtStore auto -> i8x4, exact for
the rounded file). Everything after the FT weights is copied unchanged.

Rounding inflates the eval scale slightly (noise through the convex
activation): rescale the result to the original's scale afterwards, e.g.
  nnue-trainer rescale --net out.bin --out out.s.bin --buckets 8 \
      --king-buckets kb16m --match orig.bin --val <non-screening positions>
and screen the rescaled net (val loss vs the original) before a net gate.

usage: ft_round.py IN OUT --hidden H [--king-buckets 16]"""
import argparse
import array
import sys

p = argparse.ArgumentParser()
p.add_argument("inp")
p.add_argument("out")
p.add_argument("--hidden", type=int, required=True)
p.add_argument("--king-buckets", type=int, default=16)
a = p.parse_args()
n = a.king_buckets * 768 * a.hidden
data = open(a.inp, "rb").read()
if len(data) < 2 * n:
    sys.exit(f"{a.inp}: {len(data)} bytes, fewer than the {2 * n} of the FT weights")
w = array.array("h")
w.frombytes(data[: 2 * n])
if sys.byteorder != "little":
    w.byteswap()


def r4(x):
    q = min((abs(x) + 2) // 4, 127) * 4
    return q if x >= 0 else -q


out = array.array("h", (r4(x) for x in w))
moved = sum(1 for x, y in zip(w, out) if x != y)
if sys.byteorder != "little":
    out.byteswap()
open(a.out, "wb").write(out.tobytes() + data[2 * n :])
print(f"{a.out}: {moved} of {n} FT weights moved (max |w| in {max(map(abs, w))})")
