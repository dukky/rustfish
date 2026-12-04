#!/usr/bin/env python3
"""Summarise run.py outputs. an.py <dir> base other..."""
import json, math, random, sys

D = sys.argv[1]
names = sys.argv[2:]
DB, HB = 6, 9
DL = ["d1", "d2", "d3", "d4-5", "d6-8", "d9+"]
HL = ["<=-8k", "-8k..-2k", "-2k..-500", "-500..-1", "0", "1..499", "500..2k", "2k..8k", ">=8k"]

def load(n):
    rows = [json.loads(l) for l in open(f"{D}/{n}.jsonl")]
    tot = {}
    for r in rows:
        for k, v in r["c"].items():
            t = tot.setdefault(k, [0] * len(v))
            for i, x in enumerate(v):
                t[i] += x
    return rows, tot

data = {n: load(n) for n in names}
base_rows = data[names[0]][0]

def pct(a, b):
    return 100.0 * a / b if b else float("nan")

print("== nodes (sum) and paired geo-mean ratio vs", names[0], "(95% bootstrap)")
for n in names:
    rows = data[n][0]
    tot = sum(r["nodes"] for r in rows)
    lr = [math.log(r["nodes"] / b["nodes"]) for r, b in zip(rows, base_rows)]
    m = sum(lr) / len(lr)
    random.seed(1)
    bs = sorted(sum(random.choice(lr) for _ in lr) / len(lr) for _ in range(400))
    secs = sum(r["sec"] for r in rows)
    print(f"{n:14s} nodes {tot/1e6:7.1f}M  geo {100*(math.exp(m)-1):+6.1f}% [{100*(math.exp(bs[10])-1):+.1f},{100*(math.exp(bs[389])-1):+.1f}]  time {secs:6.0f}s")

print("\n== first-move cut % at fail-high nodes / mean cut index / fail-high nodes, by depth")
print(" " * 14 + "".join(f"{d:>22s}" for d in DL))
for n in names:
    nd = data[n][1]["nd"]
    cells = []
    for d in range(DB):
        fh, first, isum = nd[d * 6 + 1], nd[d * 6 + 2], nd[d * 6 + 3]
        cells.append(f"{pct(first, fh):6.2f}% {isum/max(fh,1):5.2f} {fh/1e3:7.0f}k")
    print(f"{n:14s}" + "".join(f"{c:>22s}" for c in cells))

def bucket_table(key_n, key_cut, title):
    for grp, ds in (("d1-3", [0, 1, 2]), ("d4+", [3, 4, 5])):
        print(f"\n== {title}, {grp}: share of searched late quiets % (cut rate %)")
        print(" " * 14 + "".join(f"{h:>17s}" for h in HL))
        for n in names:
            t = data[n][1]
            N = [sum(t[key_n][d * HB + h] for d in ds) for h in range(HB)]
            C = [sum(t[key_cut][d * HB + h] for d in ds) for h in range(HB)]
            s = sum(N)
            print(f"{n:14s}" + "".join(f"{pct(N[h], s):6.1f} ({pct(C[h], N[h]):5.2f})".rjust(17) for h in range(HB)))

bucket_table("q_n", "q_cut", "main-history value")
bucket_table("c_n", "c_cut", "continuation-history value")

print("\n== late quiets: priority share %, cut% pri/non, mean R pri/non (reduced only), re-search% of reduced pri/non")
for n in names:
    pr = data[n][1]["pr"]
    out = []
    for d in range(DB):
        a = [pr[(d * 2 + 1) * 5 + k] for k in range(5)]
        b = [pr[(d * 2) * 5 + k] for k in range(5)]
        out.append(f"{DL[d]}: pri {pct(a[0], a[0]+b[0]):4.1f} cut {pct(a[1],a[0]):4.2f}/{pct(b[1],b[0]):4.2f} R {a[3]/max(a[2],1):.2f}/{b[3]/max(b[2],1):.2f} rs {pct(a[4],a[2]):4.1f}/{pct(b[4],b[2]):4.1f}")
    print(n)
    for o in out:
        print("   ", o)

print("\n== sign pairs (h>0, ch>0) at d4+: share % (cut %)")
for n in names:
    t = data[n][1]
    N = [sum(t["sp_n"][d * 4 + k] for d in (3, 4, 5)) for k in range(4)]
    C = [sum(t["sp_cut"][d * 4 + k] for d in (3, 4, 5)) for k in range(4)]
    s = sum(N)
    print(f"{n:14s} " + "  ".join(f"{lab} {pct(N[k], s):5.1f} ({pct(C[k], N[k]):5.2f})" for k, lab in enumerate(["--", "-+", "+-", "++"])))
